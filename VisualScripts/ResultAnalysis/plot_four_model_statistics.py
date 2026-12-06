"""复用已保存统计，比较四种模型；仅补齐缺失的逐格分类/形态统计。"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
CASES = ['fiducial', 'fiducial4', 'fiducial7', 'model075']
LABELS = ['Fiducial', 'Fiducial4', 'Fiducial7', 'Model0.75']
COLORS = {'Baseline': '#b7bec7', 'CNN': '#d87935', 'UNet': '#087f8c', 'Hurdle UNet': '#8064ad'}
OLD = ROOT / 'VisualScripts/ResultAnalysis/outputs/cnn_unet_statistics_20261111'
FID = ROOT / 'Results/Fiducial_Hurdle_Comparison_20261121'
OTHER = ROOT / 'Results/Hurdle_Model075_Fiducial7_Comparison_20261124'


def run(output, qa_scripts, overwrite=False, f1_mode='gate'):
    output.mkdir(parents=True, exist_ok=overwrite)
    provenance = {}

    def register(path):
        path = Path(path)
        provenance[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def csv(path):
        return pd.read_csv(register(path))

    def js(path):
        return json.loads(register(path).read_text(encoding='utf-8-sig'))

    base = csv(OLD / 'metrics.csv')
    sources = js(OLD / 'sources.json')['model_sources']
    records = []
    for row in base.to_dict('records'):
        records.append(dict(case=row['case'], model=row['model'], seed=0 if row['model']=='Baseline' else (43 if row['case']=='fiducial' and row['model']=='UNet' else 42),
                            N=row['N'], MAE=row['MAE'], RMSE=row['RMSE'], R2=row['R2'], F1=np.nan, D_shape=np.nan,
                            variant='native', source=sources[row['case']].get(row['model'], 'MACER-LR')))
    fm = csv(FID / 'metrics.csv')
    morphology = csv(FID / 'snapshot_shape/morphology_scores.csv')
    training = csv(FID / 'training.csv')
    om = csv(OTHER / 'metrics.csv')
    frames = csv(OTHER / 'frames.csv.gz')
    paths = csv(OTHER / 'sources.csv')
    supplements = []

    def map_stats(path):
        # 仅缺失的统计读取已有地图，保持严格零/正判据，与历史分析的物理单位一致。
        dat = torch.load(register(path), map_location='cpu', weights_only=False)
        y = np.asarray(dat['target_map'], dtype=np.float64).reshape(len(dat['sample_uid']), -1) * .025
        p = np.asarray(dat['prediction_map'], dtype=np.float64).reshape(y.shape) * .025
        assert np.isfinite(y).all() and np.isfinite(p).all() and (y>=0).all() and (p>=0).all()
        yp, pp = y>0, p>0
        tp, fp, fn = int((yp&pp).sum()), int((~yp&pp).sum()), int((yp&~pp).sum())
        positive = y.sum(1)>0
        q = np.divide(y, y.sum(1)[:,None], out=np.zeros_like(y), where=y.sum(1)[:,None]>0)
        r = np.divide(p, p.sum(1)[:,None], out=np.zeros_like(p), where=p.sum(1)[:,None]>0)
        ds = 1-np.minimum(q,r).sum(1).clip(0,1)
        return dict(F1=2*tp/(2*tp+fp+fn), D_shape=float(ds[positive].mean()),
                    TP=tp, FP=fp, FN=fn, N_shape=int(positive.sum()), N=len(y))

    # 旧主图的普通 UNet 保持相同训练批次和种子。
    for row in records:
        if row['model']!='UNet':
            continue
        case, seed = row['case'], row['seed']
        if case=='fiducial':
            a = fm.query("family=='UNet' and split=='out' and variant=='native' and seed==@seed").iloc[0]
            row['F1'] = 2*a.precision*a.recall/(a.precision+a.recall)
            row['D_shape'] = morphology.query("model=='UNet' and seed==@seed").iloc[0]['mean']
            row['N_shape'] = 8396
        elif case=='fiducial4':
            row.update(map_stats(ROOT/'Results'/row['source']/'out_predictions.pt'))
        else:
            fold = 'Model075' if case=='model075' else 'Fiducial7'
            a = om.query("fold==@fold and model=='UNet' and seed==@seed").iloc[0]
            f = frames.query("fold==@fold and model=='UNet' and seed==@seed")
            tp, fp, fn = f.tp.sum(), f.fp.sum(), (f.npos-f.tp).sum()
            row.update(F1=2*tp/(2*tp+fp+fn), D_shape=a.dshape, N_shape=len(f), TP=tp, FP=fp, FN=fn)

    for case in ['fiducial', 'fiducial7', 'model075']:
        for seed in [42,43,44]:
            if case=='fiducial':
                entry = training.query("family=='B' and seed==@seed").iloc[0]
                directory = ROOT/'Results/Fiducial_Hurdle_Formal'/entry.run
                a = fm.query("family=='B' and split=='out' and variant=='mean' and seed==@seed").iloc[0]
                stats = map_stats(directory/'out_predictions.pt')
                saved_shape = morphology.query("model=='B' and kind=='mean' and seed==@seed").iloc[0]['mean']
                np.testing.assert_allclose(stats['D_shape'], saved_shape, atol=1e-12)
                stats['D_shape'] = saved_shape
            else:
                fold = 'Model075' if case=='model075' else 'Fiducial7'
                directory = ROOT / paths[(paths.fold==fold)&(paths.seed==seed)&paths.source.str.contains('_Hurdle_B_')].iloc[0].source
                a = om.query("fold==@fold and model=='B mean' and seed==@seed").iloc[0]
                f = frames.query("fold==@fold and model=='B mean' and seed==@seed")
                tp, fp, fn = f.tp.sum(), f.fp.sum(), (f.npos-f.tp).sum()
                stats = dict(F1=2*tp/(2*tp+fp+fn), D_shape=a.dshape, N=len(f), N_shape=len(f), TP=tp, FP=fp, FN=fn)
            summary = js(directory/'summary.json')
            assert summary['status']=='complete' and summary['hpo'] is False
            config = js(directory/'config.json')
            assert config['seed']==seed and config['model_mode']=='hurdle_closure'
            saved = summary['evaluation']['out']['model']['all_samples']
            mae, rmse = saved['total_mae']*.025, saved['total_rmse']*.025
            np.testing.assert_allclose(mae, a.mae, rtol=1e-6)
            # 相同留出真值的总体方差由已保存的 baseline RMSE 和 R² 恢复。
            b = base[(base.case==case)&(base.model=='Baseline')].iloc[0]
            variance = b.RMSE**2/(1-b.R2)
            record = dict(case=case, model='Hurdle UNet', seed=seed, MAE=mae, RMSE=rmse,
                          R2=1-rmse**2/variance, variant='B mean', source=str(directory.relative_to(ROOT)), **stats)
            assert stats['N']==int(b.N)==saved['n']
            supplements.append(record)
            if seed==(43 if case=='fiducial' else 42):
                records.append(record)

    # F1 单独描述发生分类；连续强度输出仍统一采用 B mean。
    if f1_mode=='gate':
        occurrence = csv(ROOT/'Results/Exp2_occurrence_F1_TSS_20261205.csv')
        for record in records + supplements:
            if record['model'] not in ['UNet','Hurdle UNet']:
                continue
            kind = 'gate' if record['model']=='Hurdle UNet' else 'native'
            run_name = Path(record['source']).name
            match = occurrence[(occurrence.run==run_name)&(occurrence.output==kind)]
            assert len(match)==1, (run_name,kind)
            a = match.iloc[0]
            assert int(a.snapshots)==record['N'] and int(a.seed)==record['seed']
            # 主表和补表可能引用同一对象，保留一次原始支持集指标。
            record.setdefault('F1_mean_support',record['F1'] if kind=='gate' else np.nan)
            record.update(F1=float(a.F1),TP=int(a.TP),FP=int(a.FP),FN=int(a.FN),
                          F1_output=kind,F1_threshold=float(a.threshold))
            np.testing.assert_allclose(record['F1'],2*a.TP/(2*a.TP+a.FP+a.FN),atol=1e-12)
    data = pd.DataFrame(records)
    assert not data.duplicated(['case','model']).any() and len(data)==15
    assert np.isfinite(data[['MAE','RMSE','R2']]).all().all()
    local = data[data.model.isin(['UNet','Hurdle UNet'])]
    assert local.F1.between(0,1).all() and local.D_shape.between(0,1).all()
    data.to_csv(output/'metrics.csv', index=False)
    pd.DataFrame(supplements).to_csv(output/'hurdle_B_all_seeds.csv', index=False)
    (output/'sources.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')

    # 量化网格图：上排总量误差，下排发生位置和归一化空间形态。
    plt.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Microsoft YaHei','Arial','DejaVu Sans'], 'font.size':11, 'axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig, axes = plt.subplots(2,3,figsize=(19,10.4))
    fig.subplots_adjust(left=.06,right=.985,bottom=.16,top=.79,hspace=.55,wspace=.30)
    fig.text(.06,.96,'四个留出星系：Baseline、CNN、UNet 与 Hurdle UNet',fontsize=22,weight='bold',color='#19384b')
    subtitle = 'Exp2 整星系留出集 · Hurdle B mean 总量与形态；F1 使用发生概率头的验证集门控' if f1_mode=='gate' else 'Exp2 整星系留出集 · Hurdle 统一采用 B 组 mean 图 · 固定模型的描述性统计'
    fig.text(.06,.91,subtitle,fontsize=12,color='#59636b')
    fig.legend(handles=[Patch(facecolor=c,label=m) for m,c in COLORS.items()],loc='upper left',
               bbox_to_anchor=(.055,.885),ncol=4,frameon=False)
    definitions=[('MAE','平均绝对误差 MAE ↓','总 SFR [M☉/yr]'),
                 ('RMSE','均方根误差 RMSE ↓','总 SFR [M☉/yr]'),
                 ('R2','决定系数 R² ↑','R²'), ('F1','成星格识别 F1 ↑','F1'),
                 ('D_shape','平均空间形态距离 D_shape ↓','D_shape')]
    for ax,(metric,title,ylabel) in zip(axes.flat, definitions):
        models = list(COLORS) if metric in ['MAE','RMSE','R2'] else ['UNet','Hurdle UNet']
        width = .18 if len(models)==4 else .29
        for j,m in enumerate(models):
            values=[]
            for i,case in enumerate(CASES):
                rows=data[(data.case==case)&(data.model==m)]
                v=rows.iloc[0][metric] if len(rows) else np.nan
                xpos=i+(j-(len(models)-1)/2)*width
                if np.isfinite(v):
                    bar=ax.bar(xpos,v,width=width*.74,color=COLORS[m],zorder=3)
                    ax.bar_label(bar,labels=[f'{v:.3f}' if metric in ['F1','D_shape'] else f'{v:.2f}'],padding=4,fontsize=8.5 if len(models)==2 else 7.5,color='#253740')
                else:
                    ax.text(xpos,.04,'未训练',rotation=90,rotation_mode='anchor',ha='left',va='center',fontsize=9,color=COLORS[m],transform=ax.get_xaxis_transform())
        ax.set_title(title,loc='left',fontsize=14,pad=16,weight='bold')
        ax.set(xticks=np.arange(4),xticklabels=LABELS,ylabel=ylabel)
        ax.set_axisbelow(True); ax.margins(y=.22)
        if metric=='R2':
            ax.axhline(0,lw=.8,color='#66717a'); ax.set_ylim(-2,1.3)
        elif metric=='F1':
            ax.set_ylim(0,1.08)
        else:
            ax.set_ylim(bottom=0)
    axes[1,2].axis('off')
    notes = ['统计口径', '', '总量：每帧各网格 SFR 直接求和',
             'F1：汇总全部时间、全部网格的 TP / FP / FN',
             '真实成星格：SFR > 0',
             'D_shape：逐帧归一化空间分布的距离',
             '仅对真实总 SFR > 0 的帧取平均', '',
             '总量与形态：Hurdle B mean = p × μ',
             'Hurdle F1：发生概率 p ≥ 验证集阈值 τ' if f1_mode=='gate' else 'Hurdle F1：mean 图 SFR > 0',
             'UNet F1：原始预测图 SFR > 0', '',
             'Fiducial4：Hurdle 尚未训练']
    axes[1,2].text(0,1,'\n'.join(notes),va='top',fontsize=11,linespacing=1.65,color='#344854',transform=axes[1,2].transAxes)
    fig.text(.06,.09,'帧数：Fiducial 8429（形态 8396） · Fiducial4 8770 · Fiducial7 7025 · Model0.75 954',fontsize=10,color='#59636b')
    fig.text(.06,.055,'UNet / Hurdle：Fiducial 为 seed43，其余为 seed42；未汇总种子均值，未估计不确定度。',fontsize=10,color='#59636b')
    fig.text(.06,.022,'历史 CNN 与网格模型的训练设置存在差异；图中比较各次实验预测效果。',fontsize=10,color='#59636b')
    fig.canvas.draw()
    if qa_scripts:
        sys.path.insert(0,str(qa_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=output/'panel_alignment.json')
    for filename in ['statistics_overview.png','statistics_overview.pdf','statistics_overview.svg']:
        fig.savefig(output/filename,dpi=300,facecolor='white')
    svg = output/'statistics_overview.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
    plt.close(fig)
    print(data[['case','model','seed','MAE','RMSE','R2','F1','D_shape']].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--qa-scripts',type=Path)
    parser.add_argument('--overwrite',action='store_true',help='覆盖本脚本的同名产物；其他文件保留')
    parser.add_argument('--f1-mode',choices=['gate','mean-support'],default='gate',help='Hurdle F1：验证集门控或 mean 图严格正值支持集')
    args=parser.parse_args()
    run(args.output_dir,args.qa_scripts,args.overwrite,args.f1_mode)
