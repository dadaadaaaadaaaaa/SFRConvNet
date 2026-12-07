"""复用已保存的物理总 SFR 序列，纵向比较三个星系的 Hurdle A mean 留出历史。"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

ROOT = Path(__file__).resolve().parents[2]
FID = ROOT/'Results/Fiducial_Hurdle_Comparison_20261121'
OTHER = ROOT/'Results/Hurdle_Model075_Fiducial7_Comparison_20261124'


def run(output, qa_scripts, overwrite=False):
    output.mkdir(parents=True,exist_ok=overwrite)
    provenance = {}

    def read(path):
        provenance[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path)

    wide = read(FID/'out_series.csv')
    frames = read(OTHER/'frames.csv.gz')
    training = read(FID/'training.csv')
    paths = read(OTHER/'sources.csv')
    fm = read(FID/'metrics.csv')
    om = read(OTHER/'metrics.csv')
    tables, runs = {}, {}
    tables['Fiducial'] = pd.DataFrame({'time':wide.time,'true':wide.truth,
                                     'Hurdle A mean':wide.A42_mean,'Baseline':wide['MACER-LR0_native']})
    runs['Fiducial'] = 'Results/Fiducial_Hurdle_Formal/'+training.query("family=='A' and seed==42").iloc[0].run
    for name in ['Fiducial7','Model075']:
        a = frames[(frames.fold==name)&(frames.model=='A mean')&(frames.seed==42)].copy()
        b = frames[(frames.fold==name)&(frames.model=='MACER-LR')].copy()
        assert a.uid.is_unique and b.uid.is_unique
        a = a.merge(b[['uid','time','true','pred']],on='uid',suffixes=('','_b'),validate='one_to_one')
        np.testing.assert_array_equal(a.time,a.time_b)
        np.testing.assert_array_equal(a.true,a.true_b)
        tables[name] = a[['time','true','pred','pred_b']].rename(columns={'pred':'Hurdle A mean','pred_b':'Baseline'})
        runs[name] = paths[(paths.fold==name)&(paths.seed==42)&paths.source.str.contains('_Hurdle_A_')].iloc[0].source
    expected = {'Fiducial':8429,'Fiducial7':7025,'Model075':954}
    audit, exported = [], []
    for name,f in tables.items():
        f = f.sort_values('time').reset_index(drop=True)
        tables[name] = f
        assert len(f)==expected[name] and np.isfinite(f.to_numpy()).all()
        assert (np.diff(f.time)>0).all() and (f.iloc[:,1:]>=0).all().all()
        # 序列仅作绘图，复核已存 MAE 可发现列名、种子或物理单位误配。
        mae = np.abs(f['Hurdle A mean']-f.true).mean()
        saved = fm.query("family=='A' and seed==42 and variant=='mean' and split=='out'").iloc[0].mae if name=='Fiducial' else om[(om.fold==name)&(om.model=='A mean')&(om.seed==42)].iloc[0].mae
        np.testing.assert_allclose(mae,saved,rtol=1e-12,atol=1e-12)
        gaps = np.flatnonzero(np.diff(f.time)>5*np.median(np.diff(f.time)))+1
        audit.append({'galaxy':name,'N':len(f),'seed':42,'output':'A mean','run':runs[name],
                      'time_min':float(f.time.min()),'time_max':float(f.time.max()),'MAE_check':mae,
                      'gaps':[[float(f.time.iloc[i-1]),float(f.time.iloc[i])] for i in gaps]})
        exported.append(f.assign(galaxy=name))
    pd.concat(exported,ignore_index=True).to_csv(output/'history.csv',index=False)
    (output/'sources.json').write_text(json.dumps({'sha256':provenance,'runs':audit,'units':'Msun/yr',
        'gap_rule':'dt > 5 * median(dt); no interpolation','selection':'common seed42; no out-based model selection'},
        ensure_ascii=False,indent=2),encoding='utf-8')

    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Arial','DejaVu Sans'],
        'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'svg.fonttype':'none'})
    colors = {'true':'#252525','Hurdle A mean':'#e32636','Baseline':'#2ca02c'}
    labels = {'Fiducial':'Fiducial','Fiducial7':'Fiducial7','Model075':'Model0.75'}
    # 所有数据都在统一 0–100 范围内，两个导出版本均共享范围和刻度。
    assert max(f.iloc[:,1:].max().max() for f in tables.values())<100
    for scale in ['symlog','linear']:
        fig,axes = plt.subplots(3,1,figsize=(13,10.5),sharex=True,sharey=True)
        fig.subplots_adjust(left=.105,right=.98,bottom=.10,top=.85,hspace=.32)
        fig.text(.105,.965,'Hurdle A：三个留出星系的 SFR history',fontsize=20,weight='bold',color='#19384b')
        fig.text(.105,.925,'Exp2 held-out galaxy · seed42 · mean 输出 · 各面板使用相同坐标尺度',fontsize=11,color='#59636b')
        fig.legend(handles=[Line2D([0],[0],color=colors[k],lw=1.4,label=v) for k,v in
            [('true','True SFR'),('Hurdle A mean','Hurdle A mean'),('Baseline','MACER-LR baseline')]],
            loc='upper left',bbox_to_anchor=(.10,.907),frameon=False,ncol=3)
        for ax,(name,f) in zip(axes,tables.items()):
            t = f.time.to_numpy()
            gaps = np.flatnonzero(np.diff(t)>5*np.median(np.diff(t)))+1
            xx = np.insert(t,gaps,np.nan)
            for k in colors:
                ax.plot(xx,np.insert(f[k].to_numpy(),gaps,np.nan),color=colors[k],lw=.8 if k!='Baseline' else .65,
                        alpha=.9,zorder=3 if k=='Hurdle A mean' else 2)
            for i in gaps:
                ax.axvspan(t[i-1],t[i],color='#e9e9e9',zorder=0)
            ax.set_title(f'Held-out {labels[name]}  |  N = {len(f):,}',loc='left',fontsize=12,pad=9)
            ax.set(xlim=(.5,12.5),ylim=(0,100),ylabel=r'SFR [$M_\odot\,\mathrm{yr}^{-1}$]')
            ax.xaxis.set_major_locator(FixedLocator([2,4,6,8,10,12]))
            if scale=='symlog':
                ax.set_yscale('symlog',linthresh=1e-4)
                ax.set_yticks([0,1e-4,1e-2,1,100])
            else:
                ax.set_yticks([0,25,50,75,100])
        axes[-1].set_xlabel('Snapshot absolute time [Gyr]')
        fig.text(.105,.032,('统一 symlog 轴，线性核心 1e-4 M☉/yr；' if scale=='symlog' else '统一线性纵轴；')+
                 '灰色区间为缺失时间段，曲线断线显示。Fiducial4 的 Hurdle 尚未训练。',fontsize=9,color='#59636b')
        fig.canvas.draw()
        if qa_scripts:
            sys.path.insert(0,str(qa_scripts))
            from audit_panel_alignment import require_matplotlib_panel_alignment
            require_matplotlib_panel_alignment(fig,json_out=output/f'{scale}_alignment.json')
        for ext in ['.png','.pdf','.svg']:
            path = output/f'sfr_history_{scale}{ext}'
            fig.savefig(path,dpi=300,facecolor='white')
            if ext=='.svg':
                path.write_text('\n'.join(line.rstrip() for line in path.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
        plt.close(fig)
    print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--qa-scripts',type=Path)
    parser.add_argument('--overwrite',action='store_true',help='覆盖同目录中本脚本的同名产物')
    args = parser.parse_args()
    run(args.output_dir,args.qa_scripts,args.overwrite)
