"""按图像重采样、候选相关及尺度校准。"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from pathlib import Path

def write(out,name,rows):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.9g')

def scores(files,out):
    n=len(files)
    # 图像行号与一维排名直接回连 NPZ；只保留相关统计需要的三列
    data=np.empty((n,8084),dtype=[('c','f'),('j','f'),('p','u1')])
    for i,f in enumerate(files):
        with np.load(f) as x:
            for key,field in [('c','conf'),('j','iou'),('p','level')]:
                data[key][i]=x[field]
    rows,bins,hm=[],[],[]
    for p in [3,4,5]:
        for pool in ['all','top900','foreground']:
            a=data[:,:900] if pool=='top900' else data
            mask=a['p']==p
            if pool=='foreground':mask&=a['j']>=.5
            i,k=np.where(mask)
            c,j=a['c'][i,k],a['j'][i,k]
            high=j>=.5
            for kind,yes in [('conf25',c>.25),('top300',k<300)]:
                row=dict(layer=p,pool=pool,rule=kind,n=len(c),A=(yes&high).sum(),
                         B=(yes&~high).sum(),C=(~yes&high).sum(),D=(~yes&~high).sum())
                if len(c):
                    for name,v in [('score',c),('iou',j)]:
                        row.update({name+'_p'+str(q):np.percentile(v,q) for q in (5,25,50,75,95)})
                    row.update(mean_score=c.mean(),mean_iou=j.mean())
                rows.append(row)
            del i,k,mask
            if len(c)>1:
                pear=np.corrcoef(c,j)[0,1]
                spe=np.corrcoef(rankdata(c),rankdata(j))[0,1]
                for row in rows[-2:]:
                    row.update(pearson=pear,spearman=spe)
            for axis,v,w in [('iou',j,c),('conf',c,j)]:
                edges=np.arange(11)/10 if axis=='iou' else np.array([0,.001,.005,.01,.025,.05,.1,.2,.25,.3,.4,.5,.6,.7,.8,.9,1])
                indices=np.searchsorted(edges[1:-1],v,side='right')
                for h,(lo,hi) in enumerate(zip(edges,edges[1:])):
                    sel=indices==h
                    count=sel.sum()
                    if count:
                        quant=np.percentile(w[sel],[10,50,90])
                        bins.append(dict(layer=p,pool=pool,axis=axis,lo=lo,hi=hi,n=count,mean_other=w[sel].mean(),
                               p10=quant[0],median=quant[1],p90=quant[2],foreground=high[sel].mean()))
            if pool=='all':
                hist=np.histogram2d(c,j,bins=40,range=[[0,1],[0,1]])[0]
                hm.extend(dict(layer=p,conf_bin=u,iou_bin=v,count=int(hist[u,v])) for u,v in zip(*np.where(hist>0)))
            print(p,pool,len(c),flush=True)
    write(out,'confidence_iou_correlation',rows)
    write(out,'score_calibration',bins)
    write(out,'score_histogram',hm)

def control(out,model):
    g=pd.read_csv(out/'per_gt.csv')
    g['dense']=g['count']>=60
    g['scale']=np.where(g['size']=='Tiny',g['sub'],g['size'])
    g['border']=np.digitize(g.edge,[0,2,4],right=True)
    rng=np.random.default_rng(20270102)
    rows=[]
    # 用两组重叠量 n0*n1/(n0+n1) 作分层权重，每次抽整图再重算。
    for cohort,subset in [('All',g),('Tiny',g[g['size']=='Tiny']),('Small',g[g['size']=='Small']),
                          ('Dead',g[g.category=='Dead']),('Inflammatory',g[g.category=='Inflammatory'])]:
        for fields in [[],['size','category','touch'],['scale','category','border','thin']]:
            z=subset.copy()
            if not z.dense.nunique()==2:continue
            z['stratum']=z.groupby(fields).ngroup() if fields else 0
            arrays=[]
            for key in [False,True]:
                v=z[z.dense==key]
                index=pd.Index(range(int(z.stratum.max())+1))
                cnt=v.groupby(['image','stratum']).loss.agg(['size','sum'])
                arrays.append([cnt[t].unstack(fill_value=0).reindex(columns=index,fill_value=0).values.astype(float)
                               for t in ['size','sum']])
            def calc(n,x,m,y):
                common=(n*m)>0
                w=n*m/np.maximum(n+m,1)
                weight=w.sum(-1)
                score=((y/np.maximum(1,m)-x/np.maximum(1,n))*w).sum(-1)/np.where(weight,weight,np.nan)
                return score,(common*n).sum(-1),(common*m).sum(-1)
            (n,x),(m,y)=arrays
            delta,normal,dense=calc(n.sum(0),x.sum(0),m.sum(0),y.sum(0))
            if not normal:continue
            def boot(a,b):
                w=rng.multinomial(len(a),np.ones(len(a))/len(a),size=1000).astype(float)
                return w@a,w@b
            replicates=calc(*boot(n,x),*boot(m,y))[0]
            lo,hi=np.nanpercentile(replicates,[2.5,97.5])
            rows.append(dict(cohort=cohort,adjust='+'.join(fields) or 'raw',normal_images=len(n),dense_images=len(m),
                    normal_overlap=normal,dense_overlap=dense,delta=delta,low=lo,high=hi,draws=np.isfinite(replicates).sum()))
    write(out,'bootstrap_density',rows)
    # 以相同图像重采样验证 Query 替换后的定位收益
    v=np.load(out/'gt_by_stage.npz')
    pairs=[]
    for group,z in [('All',g),('Tiny',g[g['size']=='Tiny']),('GE60',g[g.dense])]:
        if not len(z): continue
        ids,labels=pd.factorize(z.image)
        n=np.bincount(ids)
        w=rng.multinomial(len(n),np.ones(len(n))/len(n),size=1000)
        total=w@n
        for k in v.files:
            if not k.startswith('d_') or k.endswith('filtered') or k=='d_Q0':continue
            for col in (1,3):
                d=np.bincount(ids,weights=(v[k][z.index,col]-v['d_Q0'][z.index,col]))
                lo,hi=np.percentile((w@d)/total,[2.5,97.5])
                pairs.append(dict(group=group,method=k[2:],metric='iou50' if col==1 else 'class50',
                             gt=len(z),delta=d.sum()/len(z),low=lo,high=hi))
    write(out,'paired_decoder',pairs)

def masks(out):
    files=list(Path('/data/txl/datasets/PanNuke/extracted/fold_2').rglob('masks.npy'))
    if not files:
        raise FileNotFoundError('fold 2 masks')
    source=np.load(files[0],mmap_mode='r')
    from pannuke import NAMES
    g=pd.read_csv(out/'per_gt.csv')
    tiny=g[(g['size']=='Tiny')&(g.all50==0)]
    if not len(tiny):return
    rows=[]
    for tag,z in [('Touch',tiny[tiny.edge==0]),('Interior',tiny[tiny.edge>4]),('Near',tiny[(tiny.edge>0)&(tiny.edge<=4)])]:
        for r in z.itertuples():
            grid=source[int(r.image.split('_')[-1])]
            c=NAMES.index(r.category)
            offset=0
            for k in range(c):
                sub=grid[:,:,k]
                offset+=np.unique(sub[sub>0]).size
            channel=grid[:,:,c]
            inst=int(np.unique(channel[channel>0])[r.id-offset])
            y,x=np.where(channel==inst)
            actual=[x.min(),y.min(),x.max()+1,y.max()+1]
            expected=[r.x-r.w/2,r.y-r.h/2,r.x+r.w/2,r.y+r.h/2]
            rows.append(dict(image=r.image,id=r.id,subset=tag,category=r.category,instance=inst,
                        pixels=len(x),edge_pixels=((x==0)|(x==255)|(y==0)|(y==255)).sum(),
                        box_ok=np.allclose(actual,expected,atol=1e-4)))
    write(out,'mask_review',rows)
    assert all(r['box_ok'] for r in rows)
