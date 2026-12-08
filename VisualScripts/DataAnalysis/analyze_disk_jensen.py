"""用原生 fine 气体和真实 R_h 逐块标签核算自由落体密度矩与阈值误差。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from VisualScripts.DataAnalysis.analyze_disk_sf_timescales import RUNS, time_weights
from raw_data_processing.coarsening_common import block_reduce_sum
from raw_data_processing.macer_sfr_operator import (
    MACER_G_CODE, DATA_COMPATIBLE_CSTAR, NUMBER_DENSITY_FACTOR, NUMBER_DENSITY_FLOOR,
    TEMPERATURE_FACTOR, TEMPERATURE_CEILING_K,
)

K = DATA_COMPATIBLE_CSTAR * np.sqrt(32*MACER_G_CODE/(3*np.pi))


def eligible(rho, e):
    return (NUMBER_DENSITY_FACTOR*rho > NUMBER_DENSITY_FLOOR) & (
        TEMPERATURE_FACTOR*e < TEMPERATURE_CEILING_K*rho)


def terms(rho, e, v, rc, ec):
    """两种明确的分账顺序，共用同一对细、粗自由落体反事实。"""
    red = lambda x: block_reduce_sum(x, rc.shape)
    vol = red(v)
    np.testing.assert_allclose(red(rho*v)/vol, rc, rtol=2e-7, atol=1e-12)
    np.testing.assert_allclose(red(e*v)/vol, ec, rtol=2e-7, atol=1e-12)
    h, g = eligible(rho, e), eligible(rc, ec)
    moment = K*v*rho**1.5
    hf, lf = red(h*moment), g*K*vol*rc**1.5
    full = red(moment)
    a = g*full - lf
    b = hf - g*full
    ve = red(v*h)
    re = np.divide(red(rho*v*h), ve, out=np.zeros_like(ve), where=ve>0)
    within = hf - K*ve*re**1.5
    if (a < -1e-11*np.maximum(1, full)).any() or (within < -1e-11*np.maximum(1,hf)).any():
        raise ValueError("Jensen 项出现超过舍入容差的负值")
    return vol, a, b, within, hf, lf, g


def analyze_run(args):
    name, limit = args
    base = ROOT/'data'/('disk_galaxy_'+name)
    fine = base/('fine_sfr_v6' if name.startswith('model') else 'fine_sfr_v7')
    coarse = base/'coarse_rh_12x20_sfr_v7_cell_v1'
    paths = sorted(fine.glob('*.h5'))
    if not paths or {p.name for p in paths} != {p.name for p in coarse.glob('*.h5')}:
        raise ValueError(f'{name} 缺少配对文件')
    if limit:
        paths = [paths[i] for i in np.unique(np.linspace(0,len(paths)-1,limit,dtype=int))]
    rows = []
    for path in paths:
        with h5py.File(path) as f, h5py.File(coarse/path.name) as c:
            uid = f['metadata'].attrs['parent_hr_uid']
            if uid != c['metadata'].attrs['parent_hr_uid'] or f.attrs['time'] != c.attrs['time']:
                raise ValueError(f'{path} 的来源或时间不匹配')
            def field(handle, key):
                return np.asarray(handle[key], dtype=np.float64)
            vol, a, b, within, hf, lf, gate = terms(
                field(f,'snapshot/density'), field(f,'snapshot/gas_energy'),field(f,'geometry/cell_volume'),
                field(c,'snapshot/density'), field(c,'snapshot/gas_energy'))
            np.testing.assert_allclose(vol, c['geometry/cell_volume'], rtol=1e-11)
            canon = c['sfr_supervision/canonical']
            y, base_sfr, delta = [field(canon,k) for k in ('Y_alpha_cell','B_alpha_cell','C_alpha_true_cell')]
            np.testing.assert_allclose(delta,y-base_sfr,atol=1e-11)
            np.testing.assert_allclose(y.sum(), f['sfr_supervision/canonical/Y_alpha'][()],rtol=1e-9,atol=1e-11)
            rem = (y-hf)+(lf-base_sfr)
            np.testing.assert_allclose(delta,a+b+rem,rtol=1e-10,atol=1e-10)
            arrays = dict(y=y, baseline=base_sfr, delta=delta, A=a, B=b, R=rem, A_within=within,
                          B_missed=np.where(gate,0.,b), B_admitted=np.where(gate,b,0.),
                          hr_difference=y-hf, lr_difference=lf-base_sfr,
                          abs_cell=np.abs(delta), abs_cell_after_A=np.abs(delta-a),
                          abs_cell_after_within=np.abs(delta-within))
            row = {k: .025*v.sum() for k,v in arrays.items()}
            row.update(run=name, uid=uid, idx=int(path.stem), time=f.attrs['time'])
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(data):
    rows = []
    for run,d in data.groupby('run',sort=False):
        d=d.sort_values('time')
        dt=.0125 if run.startswith('model') else .00125
        w=time_weights(d.time,dt)
        if d.uid.duplicated().any() or not w.sum()>0:
            raise ValueError('重复帧或无覆盖时间')
        avg=lambda x: np.average(x,weights=w)
        row=dict(run=run,n=len(d),covered_gyr=w.sum())
        for k in d.columns.difference(['run','uid','idx','time']):
            row[k]=avg(d[k])
        for k in ['A','B','R','A_within']:
            row[k+'_net_pct']=100*row[k]/row['delta']
        row['cell_L1_gain_pct']=100*(1-row['abs_cell_after_A']/row['abs_cell'])
        row['snapshot_L1_gain_pct']=100*(1-avg(abs(d.delta-d.A))/avg(abs(d.delta)))
        rows.append(row)
    return pd.DataFrame(rows)


def predict_from_baseline(data):
    """留一运行外推快照总 A，仅训练一个斜率，避免目标星系参与拟合。"""
    groups={}
    for run,d in data.groupby('run',sort=False):
        d=d.sort_values('time')
        w=time_weights(d.time,.0125 if run.startswith('model') else .00125)
        groups[run]=(d,w/w.sum())
    rows=[]
    for test,(d,w) in groups.items():
        train=[(t,v) for run,(t,v) in groups.items() if run!=test]
        # 每个训练运行权重相等，内部按已覆盖时间加权。
        slope=sum(v@(t.A*t.baseline) for t,v in train)/sum(v@(t.baseline**2) for t,v in train)
        center=np.mean([v@t.A for t,v in train])
        pred=slope*d.baseline
        mse=w@((d.A-pred)**2)
        rows.append(dict(run=test,slope=slope,A_rmse=np.sqrt(mse),
                         A_rmse_train_mean=np.sqrt(w@((d.A-center)**2)),
                         A_rmse_zero=np.sqrt(w@(d.A**2)),
                         snapshot_L1_gain_pct=100*(1-w@abs(d.delta-pred)/(w@abs(d.delta)))))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=5) as pool:
        tables=list(pool.map(analyze_run, [(r,3 if args.smoke else None) for r in RUNS]))
    data=pd.concat(tables,ignore_index=True)
    data.to_parquet(args.output/'snapshots.parquet',index=False)
    if not args.smoke:
        summarize(data).to_csv(args.output/'summary.csv',index=False)
        predict_from_baseline(data).to_csv(args.output/'heldout_A.csv',index=False)
