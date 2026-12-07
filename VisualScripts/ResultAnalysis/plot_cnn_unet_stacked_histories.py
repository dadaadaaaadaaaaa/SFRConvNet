"""分别纵向排列普通 UNet 和 CNN 的四折 SFR history，沿用已核验主对照。"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from VisualScripts.ResultAnalysis.plot_cnn_unet_histories import align_predictions, legacy_times
from VisualScripts.ResultAnalysis.analyze_sfr_unet import load_predictions, file_hash


def run(output,qa_scripts):
    output.mkdir(parents=True,exist_ok=False)
    source = ROOT/'VisualScripts/ResultAnalysis/outputs/cnn_unet_histories_baseline_20261111'
    saved = json.loads((source/'sources.json').read_text(encoding='utf-8'))['sources']
    metrics = pd.read_csv(source/'metrics.csv')
    hashes = {str((source/k).relative_to(ROOT)):file_hash(source/k) for k in ['sources.json','metrics.csv']}
    cases = ['fiducial','fiducial4','fiducial7','model075']
    labels = ['Fiducial','Fiducial4','Fiducial7','Model0.75']
    tables,audits = {},{}
    for case in cases:
        spec = saved[case]
        directory = ROOT/'Results'/spec['UNet']
        def read(name):
            path = directory/(name+'.json')
            hashes[str(path.relative_to(ROOT))] = file_hash(path)
            return json.loads(path.read_text(encoding='utf-8'))
        summary,contract,manifest = read('summary'),read('contract'),read('split_manifest')
        assert summary['status']=='complete' and summary['hpo'] is False
        path = directory/'out_predictions.pt'
        hashes[str(path.relative_to(ROOT))] = file_hash(path)
        data = load_predictions(path,identity=manifest['out'],expected_loss=contract['loss'],
                                expected_groups=contract['cache_metadata']['held_out_groups'])
        u = pd.DataFrame(dict(uid=data['sample_uid'],parent=data['parent_hr_uid'],time=data['time'],
            Y=data['target_total']*.025,P=data['prediction_total']*.025,B=data['baseline_total']*.025))
        del data
        path = ROOT/'Results'/spec['CNN']/'held_out_test_predictions.csv'
        hashes[str(path.relative_to(ROOT))] = file_hash(path)
        c = pd.read_csv(path).rename(columns={'sample_uid':'uid','parent_hr_uid':'parent','sfr_true':'Y','sfr_pred':'P'})
        c[['Y','P']] *= .025
        if case=='fiducial4':
            c['time'],_ = legacy_times(c.time.to_numpy(),spec['legacy_time_mapping'])
        f,audit = align_predictions(c,u,legacy=case=='fiducial4')
        assert len(f)==spec['matched_N'] and np.isfinite(f.to_numpy()).all()
        assert (f.iloc[:,1:]>=0).all().all() and (np.diff(f.time)>0).all()
        for model in ['UNet','CNN','Baseline']:
            mae = np.abs(f[model]-f.Y).mean()
            reference = metrics[(metrics.case==case)&(metrics.model==model)].iloc[0].MAE
            np.testing.assert_allclose(mae,reference,rtol=1e-12,atol=1e-12)
        tables[case]=f
        audits[case] = dict(**audit,CNN=spec['CNN'],UNet=spec['UNet'])
    # 保持与 Hurdle A 图相同的显示范围，任何超范围值都会阻止导出。
    assert max(f[['Y','UNet','CNN','Baseline']].max().max() for f in tables.values())<100
    pd.concat([f.assign(galaxy=case) for case,f in tables.items()],ignore_index=True).to_csv(output/'history.csv',index=False)
    (output/'sources.json').write_text(json.dumps(dict(sha256=hashes,sources=audits,units='Msun/yr',
        gap_rule='dt > 5*median(dt); no interpolation'),ensure_ascii=False,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Arial','DejaVu Sans'],
        'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'svg.fonttype':'none'})
    for model in ['UNet','CNN']:
        for scale in ['symlog','linear']:
            fig,axes=plt.subplots(4,1,figsize=(13,13.6),sharex=True,sharey=True)
            fig.subplots_adjust(left=.105,right=.98,bottom=.105,top=.88,hspace=.34)
            fig.text(.105,.97,f'{model}：四个留出星系的 SFR history',fontsize=20,weight='bold',color='#19384b')
            fig.text(.105,.941,'Exp2 held-out galaxy · 沿用既定主对照实验 · 各面板使用相同坐标尺度',fontsize=11,color='#59636b')
            colors={'Y':'#252525',model:'#e32636','Baseline':'#2ca02c'}
            fig.legend(handles=[Line2D([0],[0],color=c,lw=1.4,label={'Y':'True SFR','Baseline':'MACER-LR baseline'}.get(k,k))
                for k,c in colors.items()],loc='upper left',bbox_to_anchor=(.10,.925),frameon=False,ncol=3)
            for ax,case,label in zip(axes,cases,labels):
                f=tables[case];t=f.time.to_numpy()
                gaps=np.flatnonzero(np.diff(t)>5*np.median(np.diff(t)))+1
                xx=np.insert(t,gaps,np.nan)
                for k,c in colors.items():
                    ax.plot(xx,np.insert(f[k].to_numpy(),gaps,np.nan),color=c,lw=.65 if k=='Baseline' else .8,
                            alpha=.9,zorder=3 if k==model else 2)
                for i in gaps:
                    ax.axvspan(t[i-1],t[i],color='#e9e9e9',zorder=0)
                ax.set_title(f'Held-out {label}  |  N = {len(f):,}',loc='left',fontsize=12,pad=9)
                ax.set(xlim=(.5,12.5),ylim=(0,100),ylabel=r'SFR [$M_\odot\,\mathrm{yr}^{-1}$]')
                ax.set_xticks([2,4,6,8,10,12])
                if scale=='symlog':
                    ax.set_yscale('symlog',linthresh=1e-4);ax.set_yticks([0,1e-4,1e-2,1,100])
                else:
                    ax.set_yticks([0,25,50,75,100])
            axes[-1].set_xlabel('Snapshot absolute time [Gyr]')
            fig.text(.105,.052,'统一 '+('symlog 轴，线性核心 1e-4 M☉/yr' if scale=='symlog' else '线性纵轴')+'；灰色区间为缺失时间段，曲线断线显示。',fontsize=9,color='#59636b')
            fig.text(.105,.025,'UNet Fiducial 使用 seed43，其余使用 seed42；CNN Fiducial 使用 Trial43。历史实验的训练设置存在差异。',fontsize=9,color='#59636b')
            fig.canvas.draw()
            prefix=f'{model.lower()}_sfr_history_{scale}'
            if qa_scripts:
                sys.path.insert(0,str(qa_scripts))
                from audit_panel_alignment import require_matplotlib_panel_alignment
                require_matplotlib_panel_alignment(fig,json_out=output/f'{prefix}_alignment.json')
            for ext in ['.png','.pdf','.svg']:
                path=output/(prefix+ext);fig.savefig(path,dpi=300,facecolor='white')
                if ext=='.svg':
                    path.write_text('\n'.join(line.rstrip() for line in path.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
            plt.close(fig)
    print({k:len(v) for k,v in tables.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--qa-scripts',type=Path)
    args=parser.parse_args()
    run(args.output_dir,args.qa_scripts)
