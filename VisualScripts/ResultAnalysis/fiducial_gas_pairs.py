"""留出 Fiducial 的跨星系气体近邻、逐帧预测差和时间块诊断；不重新训练。"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.collections import LineCollection

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/"Results/Fiducial_Gas_Pairs_20261203"
SRC=ROOT/"Results/Exp2_UMAP_20261130/Fiducial"
MODELS=["UNet","HurdleA"]
COLS=["pca","rho","T","cool","rho_top"]
Q=[.5,.75,.9,.95]
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
def load(p):
    return torch.load(p,map_location="cpu",mmap=True,weights_only=False)
def sha(p):
    with open(p,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def setup():
    d=pd.read_csv(SRC/"coordinates_and_metrics.csv.gz")
    s=read(SRC/"sources.json")
    dirs=[ROOT/"Results"/s["UNet"]["run"],ROOT/"Results/Fiducial_Hurdle_Formal"/s["HurdleA"]["run"]]
    prefix=read(dirs[0]/"config.json")["data_exp"]
    contract=read(dirs[0]/"contract.json")
    assert d.uid.is_unique and np.array_equal(d.uid,pd.read_csv(SRC/"snapshots.csv.gz").uid)
    raws={}; rows=np.full(len(d),-1); maps=np.zeros((len(d),3,240),np.float32)
    for sp in ["train","test","out"]:
        path=ROOT/".cache"/(prefix+sp+".pt")
        con={**contract["data"]["train_val"],**contract["evaluation_identities"]}[sp]
        assert sha(path)==con["scalar_sha256"]
        raw=load(path);raws[sp]=raw
        ids=pd.Index(raw["sample_identity"]["sample_uid"])
        lookup=dict(zip(ids,range(len(ids))))
        ix=d.index[d.split==sp].to_numpy()
        rows[ix]=[lookup[u] for u in d.uid[ix]]
        assert set(ids)==set(d.uid[ix])
        channels=contract["data"]["input_channels"]
        cc=[channels.index(i) for i in ["density","temperature","cooling_rate_density"]]
        for start in range(0,len(ix),250):
            block=ix[start:start+250]
            x=np.asarray(raw["tensors"]["x"])[rows[block]]
            maps[block]=x[:,cc].reshape(-1,3,240)
            a=x.reshape(-1,12,3,4,5,4).mean((3,5)).reshape(-1,180)
            np.testing.assert_allclose(a,np.load(SRC/"gas.npy",mmap_mode="r")[block],rtol=5e-5,atol=2e-5)
    return d,dirs,raws,rows,maps,prefix
def build(d,maps):
    gas=np.load(SRC/"gas.npy"); ref=d.train_reference.to_numpy(bool)
    train=d.index[d.split=="train"].to_numpy()
    assert (d.split[ref]=="train").all()
    scale=StandardScaler().fit(gas[ref]); a=scale.transform(gas)[:,scale.var_>1e-12]
    pca=PCA(32,svd_solver="randomized",random_state=42).fit(a[ref])
    z=np.ascontiguousarray(pca.transform(a))
    xy=d[["gas_1","gas_2"]].to_numpy()
    g=d.galaxy.to_numpy(); splits=d.split.to_numpy()
    # 每个星系的固定半 Gyr 块只取一个最近帧，避免五近邻全是相邻输出。
    groups=pd.factorize(pd.MultiIndex.from_arrays([g[train],np.floor(d.time[train]*2).astype(int)]))[0]
    pieces=[]
    for origin in np.unique(g):
        query=np.flatnonzero((g==origin)&(splits!="val"))
        bank=train[g[train]!=origin]; labels=groups[g[train]!=origin]
        by=[np.flatnonzero(labels==v) for v in np.unique(labels)]
        for start in range(0,len(query),180):
            qi=query[start:start+180]; ar=np.arange(len(qi))
            dist=cdist(z[qi],z[bank])
            local=np.stack([q[dist[:,q].argmin(1)] for q in by],axis=1)
            order=np.argsort(dist[ar[:,None],local],axis=1)[:,:5]
            top=local[ar[:,None],order]
            uu=cdist(xy[qi],xy[bank]).argmin(1)
            for rank,j in enumerate([*top.T,uu],1):
                ri=bank[j]; delta=np.square(maps[qi]-maps[ri])
                df=pd.DataFrame(dict(q=qi,n=ri,rank=rank if rank<=5 else 0,
                    pca=dist[ar,j],xy=np.linalg.norm(xy[qi]-xy[ri],axis=1),
                    rho_top=np.sqrt(np.partition(delta[:,0],-12)[:,-12:].mean(1))))
                df[["rho","T","cool"]]=np.sqrt(delta.mean(2)); pieces.append(df)
    t=pd.concat(pieces,ignore_index=True)
    t["query_galaxy"]=g[t.q]; t["split"]=splits[t.q]
    # 各训练星系赋相同总权重；排序加权分位数取经验分布首次越过阈值处。
    c=t[(t.split=="train")&(t["rank"]==1)]
    w=1/c.groupby("query_galaxy").q.transform("size").to_numpy()
    thresholds={}
    for k in COLS:
        ix=np.argsort(c[k].to_numpy()); cum=np.cumsum(w[ix])/sum(w)
        thresholds[k]=[float(c[k].to_numpy()[ix[np.searchsorted(cum,q)]]) for q in Q]
    for j,p in enumerate(Q):
        t["pass"+str(round(100*p))]=np.all(t[COLS].to_numpy()<=(np.array([thresholds[k][j] for k in COLS])+1e-12),axis=1)
    for v in ["uid","galaxy","time","true","UNet_error","HurdleA_error","UNet_shape","HurdleA_shape"]:
        for col in ["q","n"]:
            t[col+"_"+v]=d[v].to_numpy()[t[col]]
    t["delta_true"]=t.q_true-t.n_true
    for m in MODELS:
        t[m+"_gap_error"]=t["q_"+m+"_error"]-t["n_"+m+"_error"]
        t[m+"_delta_pred"]=t.delta_true+t[m+"_gap_error"]
    t.to_csv(HERE/"pairs.csv.gz",index=False)
    pd.DataFrame(thresholds,index=Q).to_csv(HERE/"thresholds.csv",index_label="quantile")
    return t
def metrics(t):
    def summary(x):
        r=dict(N=len(x),median_truth=x.q_true.median(),neighbor_abs_gap=x.delta_true.abs().mean(),unique_neighbors=x.n.nunique())
        for m in MODELS:
            e=x["q_"+m+"_error"]; ne=x["n_"+m+"_error"]; gap=x[m+"_gap_error"]
            r.update({m+"_"+k:v for k,v in dict(mae=e.abs().mean(),neighbor_mae=ne.abs().mean(),bias=e.mean(),gap_bias=gap.mean(),gap_mae=gap.abs().mean(),shape=x["q_"+m+"_shape"].mean(),wape=100*e.abs().sum()/x.q_true.sum() if x.q_true.sum()>0 else np.nan).items()})
        return r
    records=[]
    for sp in ["train","test","out"]:
        for rank in [1,0]:
            s=t.query("split==@sp and rank==@rank")
            for sel in ["all","pass50","pass75","pass90","pass95","fail95"]:
                v=s if sel=="all" else s[~s.pass95 if sel=="fail95" else s[sel]]
                if len(v): records.append(dict(split=sp,rank=rank,selection=sel,**summary(v)))
    pd.DataFrame(records).to_csv(HERE/"summary.csv",index=False)
    rec=[]
    for rank in [0,1]:
        s=t.query("split=='out' and rank==@rank").copy()
        s["block"]=np.floor(s.q_time*2).astype(int)
        rng=np.random.default_rng(42)
        for sel,v in [("all",s),("pass95",s[s.pass95]),("fail95",s[~s.pass95])]:
            if v.empty: continue
            for metric in ["mae","gap_mae","gap_bias"]:
                cols=[("q_"+m+"_error" if metric=="mae" else m+"_gap_error") for m in MODELS]
                z=v[cols] if metric=="gap_bias" else v[cols].abs()
                a=(z.iloc[:,1]-z.iloc[:,0]).groupby(v.block).agg(["sum","count"])
                draws=rng.integers(0,len(a),(4000,len(a))); e=a["sum"].to_numpy()[draws].sum(1)/a["count"].to_numpy()[draws].sum(1)
                rec.append(dict(rank=rank,selection=sel,metric=metric,blocks=len(a),difference=a["sum"].sum()/a["count"].sum(),low=np.quantile(e,.025),high=np.quantile(e,.975)))
    pd.DataFrame(rec).to_csv(HERE/"paired_intervals.csv",index=False)
    s.groupby(["n_galaxy","pass95"]).apply(summary,include_groups=False).to_json(HERE/"by_source.json",force_ascii=False,indent=2)
    # 用前五个不同时间块的邻居作敏感性检查，同时保存每帧近邻真值范围。
    near=t.query("split=='out' and rank>0")
    f=near.groupby("q").agg(n_true_min=("n_true","min"),n_true_median=("n_true","median"),n_true_max=("n_true","max"),n_pass=("pass95","sum"))
    for m in MODELS: f[m+"_neighbor_error_median"]=near.groupby("q")["n_"+m+"_error"].median()
    f=f.join(s.set_index("q")[["q_uid","q_true","pass95","q_UNet_error","q_HurdleA_error"]])
    f.to_csv(HERE/"five_neighbors.csv.gz")
    test=t.query("split=='test' and rank==1 and pass95")
    pd.DataFrame([dict(galaxy=k,**summary(v)) for k,v in test.groupby("query_galaxy")]).to_csv(HERE/"seen_test.csv",index=False)
def overview(d,t):
    s=t.query("rank==0 and split=='out'"); v=s[s.pass95]
    fig,ax=plt.subplots(1,3,figsize=(13,4.0),layout="constrained")
    for g,a in d[d.split=="train"].groupby("galaxy"):
        ax[0].scatter(a.gas_1,a.gas_2,s=2,alpha=.5,label=g.replace("disk_galaxy_",""))
    xy=d[["gas_1","gas_2"]].to_numpy()
    ax[0].scatter(*xy[s.q].T,s=1,c="grey",alpha=.22,label="Fiducial")
    sample=v.sort_values("q_time").iloc[np.linspace(0,len(v)-1,min(35,len(v))).astype(int)]
    ax[0].add_collection(LineCollection(np.stack([xy[sample.q],xy[sample.n]],axis=1),colors="black",linewidths=.55,alpha=.65))
    ax[0].legend(fontsize=7,markerscale=2); ax[0].set(title="Gas UMAP and matched pairs",xlabel="UMAP 1",ylabel="UMAP 2")
    for ax1,m in zip(ax[1:],MODELS):
        x=v.delta_true.to_numpy();y=v[m+"_delta_pred"].to_numpy()
        def trans(a): return np.arcsinh(a/.1)
        a,b=trans(x),trans(y); lim=max(np.abs(np.r_[a,b]).max(),1)*1.04
        h=ax1.hexbin(a,b,gridsize=43,mincnt=1,bins="log",cmap="viridis",extent=(-lim,lim,-lim,lim))
        ax1.plot([-lim,lim],[-lim,lim],"--",c="firebrick",lw=1); ticks=np.array([-300,-30,-3,-.3,0,.3,3,30,300]);ticks=ticks[np.abs(trans(ticks))<lim]
        ax1.set(xticks=trans(ticks),yticks=trans(ticks),xticklabels=ticks,yticklabels=ticks,xlim=(-lim,lim),ylim=(-lim,lim),aspect="equal",title=m+" | matched subset",xlabel="True SFR difference",ylabel="Predicted SFR difference")
        ax1.tick_params(labelsize=8);fig.colorbar(h,ax=ax1,shrink=.72,label="Snapshots")
    fig.savefig(HERE/"overview.png",dpi=170);plt.close(fig)

@torch.inference_mode()
def case_maps(d,dirs,raws,rows,prefix,t):
    sys.path.insert(0,str(ROOT))
    from Experiment.SFRUNet import SFRUNet
    from Experiment.cell_sfr_objective import compose_cell_sfr
    from Experiment.hurdle_sfr import HurdleCellSFRLoss

    s=t.query("rank==0 and split=='out' and pass95").copy()
    err=(s.UNet_gap_error.abs()+s.HurdleA_gap_error.abs())/2
    mag=s.delta_true.abs()
    large=s[mag>=mag.quantile(.9)]
    ids=[(err-err.median()).abs().idxmin()]
    for frac in [.1,.9]:
        ids.append((err[large.index]-err[large.index].quantile(frac)).abs().idxmin())
    selected=s.loc[ids].copy()
    chosen=[]
    ns=np.load(ROOT/".cache"/(prefix+"norm.npz"),allow_pickle=True)
    chans=list(ns["input_channels"]); idx=[chans.index(x) for x in ["density","temperature","cooling_rate_density"]]
    sources=read(SRC/"sources.json")
    con=read(dirs[0]/"contract.json")
    for split in ("train","out"):
        p=ROOT/".cache"/(prefix+split+"_cells.pt"); assert sha(p)=={**con["data"]["train_val"],**con["evaluation_identities"]}[split]["cell_sha256"]
        raws[split+"_cells"]=load(p)
    preds=[]; models=[]
    for m,dr in zip(MODELS,dirs):
        assert sha(dr/"best.pt")==sources[m]["best_sha256"]
        preds.append(load(dr/"out_predictions.pt"))
        ck=load(dr/"best.pt"); net=SFRUNet(**ck["model_contract"]["config"]).eval()
        net.load_state_dict(ck["model"]); loss=ck["loss_contract"]
        obj=HurdleCellSFRLoss(dict(loss,source_split="train"),mode="hurdle_closure",amount_scale=loss["amount_scale"]) if m=="HurdleA" else None
        models.append((net,loss,obj))
    d_out=d[d.split=="out"]; out_index={uid:i for i,uid in enumerate(d_out.uid)}
    for it,(case,r) in enumerate(selected.iterrows(),1):
        grids=[]; names=[]; total_rows=[]
        for j in [int(r.q),int(r.n)]:
            a=d.iloc[j]; sp=a.split; row=int(rows[j]); scalar=raws[sp]; side=raws[sp+"_cells"]
            assert scalar["sample_identity"]["sample_uid"][row]==side["sample_identity"]["sample_uid"][row]==a.uid
            ten=scalar["tensors"]; x=torch.as_tensor(ten["x"][row:row+1]).float(); coord=torch.as_tensor(ten["coord"][row:row+1]).float()
            physical=x.numpy().astype(float)*ns["std"]+ns["mean"]
            for ch in idx:
                if ns["log_transform_mask"][ch]:physical[:,ch]=np.expm1(physical[:,ch])
            grid=[physical[0,ch].copy() for ch in idx]
            y=np.asarray(side["tensors"]["target_sfr_map_physical"][row]).reshape(12,20)*.025
            np.testing.assert_allclose(y.sum(),a.true,rtol=1e-6,atol=1e-9)
            b=torch.as_tensor(side["tensors"]["macer_sfr_baseline_map"][row]).double().reshape(1,1,12,20)
            grid.append(y)
            for m,exp,(net,loss,obj) in zip(MODELS,preds,models):
                if sp=="out":
                    k=out_index[a.uid];assert exp["sample_uid"][k]==a.uid
                    pp=np.asarray(exp["prediction_map"][k]).reshape(12,20)*.025
                else:
                    z=net(x,coord[:,:1],coord[:,1:2])
                    out=obj.compose(z,b) if obj else compose_cell_sfr(z,b,closure_scale=loss["closure_scale"],output_constraint=loss["output_constraint"])
                    pp=out["sfr_map_physical"].numpy().reshape(12,20)*.025
                drift=abs(pp.sum()-a.true-a[m+"_error"])/max(1,pp.sum(),a.true)
                assert drift<.02,(m,j,drift)
                grid.append(pp)
                total_rows.append(dict(case=it,uid=a.uid,role=sp,time=a.time,galaxy=a.galaxy,model=m,true=a.true,table_pred=a.true+a[m+"_error"],map_sum=float(pp.sum()),relative_replay_drift=drift))
            names.append(a.galaxy.replace("disk_galaxy_","")+"\n"+f"{a.time:.5f} Gyr")
            grids.append(grid)
        fig,axes=plt.subplots(2,6,figsize=(14,4.9),layout="constrained")
        for c,title in enumerate(["Gas density","Temperature (K)","Cooling rate density","HR truth","UNet","Hurdle A mean"]):
            vals=np.concatenate([np.ravel(y) for row in grids for y in (row[3:] if c>=3 else [row[c]])])
            pos=vals[vals>0]; hi=pos.max() if len(pos) else 1
            lo=max(pos.min() if len(pos) else 1e-6,hi*(1e-5 if c>=3 else 1e-6))
            norm=LogNorm(min(lo,hi*.98),hi)
            cmap=plt.get_cmap("magma" if c>=3 else "viridis").copy();cmap.set_bad("black")
            for k in range(2):
                ax=axes[k,c];v=grids[k][c]
                ax.imshow(np.ma.masked_less_equal(v,0),origin="lower",norm=norm,cmap=cmap,interpolation="nearest")
                label=(title+"\n" if k==0 else "")+(f"sum {v.sum():.3g}" if c>=3 else "")
                ax.set_title(label,fontsize=10);ax.set_xticks([0,10,19]);ax.set_yticks([0,6,11])
                if c==0:ax.set_ylabel(names[k],fontsize=9)
                if k==1:ax.set_xlabel("Radial cell",fontsize=8)
            cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=axes[:,c],location="bottom",shrink=.88,pad=.04,aspect=22)
            cb.ax.tick_params(labelsize=7)
        caption=["Typical pair error","Large true gap recovered","Large true gap, larger mismatch"][it-1]
        fig.suptitle(f"{caption} | Fiducial vs actual training neighbor | SFR in solar masses per year",fontsize=14)
        fig.savefig(HERE/f"case_{it}.png",dpi=155);plt.close(fig)
        chosen.extend(total_rows)
    pd.DataFrame(chosen).to_csv(HERE/"cases.csv",index=False)

def extra(d,raws,rows,prefix,t):
    base=np.full(len(d),np.nan)
    for sp in ["train","test","out"]:
        side=load(ROOT/".cache"/(prefix+sp+"_cells.pt"))
        ix=d.index[d.split==sp]; ids=np.asarray(side["sample_identity"]["sample_uid"])
        np.testing.assert_array_equal(d.uid[ix],ids[rows[ix]])
        b=np.asarray(side["tensors"]["macer_sfr_baseline_map"]).reshape(len(ids),-1).sum(1)*.025
        base[ix]=b[rows[ix]]
    tmp=t.query("split=='out' and rank in [0,1]").copy()
    records=[]
    for rank,x in tmp.groupby("rank"):
        for sel,s in [("pass95",x[x.pass95]),("fail95",x[~x.pass95]),("all",x)]:
            q,n=s.q.to_numpy(),s.n.to_numpy(); y=s.q_true.to_numpy()
            b=base[q]; g=b-base[n]-s.delta_true.to_numpy()
            u=s.q_UNet_error.abs().to_numpy();h=s.q_HurdleA_error.abs().to_numpy();mask=np.ones(len(u),bool);i=np.argmax(u);mask[i]=False
            records.append(dict(rank=rank,subset=sel,N=len(s),baseline_mae=np.mean(np.abs(b-y)),baseline_wape=100*np.abs(b-y).sum()/y.sum(),baseline_gap_mae=np.abs(g).mean(),largest_unet_time=s.q_time.iloc[i],one_removed_unet=u[mask].mean(),one_removed_hurdle=h[mask].mean(),n_Model11=sum(s.n_galaxy.str.endswith("model_1_1")),n_Model075=sum(s.n_galaxy.str.endswith("model_0_75"))))
    pd.DataFrame(records).to_csv(HERE/"controls.csv",index=False)
    test=t.query("split=='test' and rank==0 and pass95")
    test.groupby("query_galaxy").agg(N=("q","size"),median_true=("q_true","median"),UNet_MAE=("q_UNet_error",lambda a:a.abs().mean()),HurdleA_MAE=("q_HurdleA_error",lambda a:a.abs().mean())).to_csv(HERE/"umap_seen_test.csv")
    # 在气体 UMAP 的本地放大图上标出三对样例；圆与叉的距离均为真实二维坐标。
    cases=pd.read_csv(HERE/"cases.csv").drop_duplicates(["case","role"])
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    for (k,c),ax in zip(cases.groupby("case"),axes):
        pair=d.set_index("uid").loc[c.uid];xy=pair[["gas_1","gas_2"]].to_numpy()
        center=xy.mean(0);half=max(np.linalg.norm(xy[0]-xy[1])*2.5,.075)
        loc=d[(abs(d.gas_1-center[0])<half)&(abs(d.gas_2-center[1])<half)&d.split.isin(["train","out"])]
        for sp,color in [("train","darkorange"),("out","steelblue")]:
            v=loc[loc.split==sp];ax.scatter(v.gas_1,v.gas_2,c=color,s=12,alpha=.38,label=sp)
        ax.plot(*xy.T,c="black",lw=1);ax.scatter(*xy[0],s=145,facecolors="none",edgecolors="navy",lw=1.6,label="query");ax.scatter(*xy[1],s=80,c="darkred",marker="x",label="neighbor")
        ax.set(xlim=(center[0]-half,center[0]+half),ylim=(center[1]-half,center[1]+half),aspect="equal",xlabel="Gas UMAP 1",ylabel="Gas UMAP 2",title=f"Case {k} | 2D distance {np.linalg.norm(xy[0]-xy[1]):.4g}")
    axes[-1].legend(fontsize=7);fig.savefig(HERE/"umap_closeups.png",dpi=160);plt.close(fig)

if __name__=="__main__":
    HERE.mkdir(exist_ok=True); torch.set_num_threads(2)
    with threadpool_limits(limits=3):
        d,dirs,raws,rows,maps,prefix=setup()
        if "--reuse-pairs" in sys.argv:t=pd.read_csv(HERE/"pairs.csv.gz")
        else:
            t=build(d,maps)
        metrics(t);overview(d,t);case_maps(d,dirs,raws,rows,prefix,t);extra(d,raws,rows,prefix,t)
