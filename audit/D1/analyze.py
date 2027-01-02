"""分阶段流式分析。只保留 GT 级矩阵及用于 AP 的匹配标志。"""
import argparse,time,json
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from run_d1 import ROOT,NAMES,F,HASH
from selection import SCALES,matrices,DECODE,ORACLE
from geometry import geometry,errors

DENS=['Empty','Normal','Dense','Very Dense']
SIZES=['Tiny','Small','Medium','Large']
MET=F+['best_iou','best_conf','center_error','rank']
OUT=ROOT/'runs/audit/D1'

def summarize(gt,b,c,conf,j,dist,rank):
    n=len(gt)
    ii=np.arange(n)
    if not len(b):
        return np.column_stack([np.zeros((n,6)),np.full((n,3),np.nan)]),np.array([0,0,0,0,n])
    chosen=j.argmax(1)
    v=j[ii,chosen]
    hit=j>=.5
    fg=hit.any(0)
    unique=len(np.unique(j[:,fg].argmax(0))) if fg.any() else 0
    one=(maximum_bipartite_matching(csr_matrix(hit),perm_type='column')>=0).sum() if fg.any() else 0
    m=np.column_stack([v>=.3,v>=.5,v>=.75,(hit&(c==gt[:,0,None])).any(1),dist.min(1)<=12,
                       v,conf[chosen],dist[ii,chosen],rank[chosen]])
    return m,np.array([len(b),fg.sum(),unique,one,n])

def first(mask):
    return np.where(mask.any(1),mask.argmax(1)+1,0)

def image(x,stem):
    gt=x['gt']
    n=len(gt)
    den=DENS[np.searchsorted([1,60,100],n,side='right')]
    box=gt[:,1:]*256
    area=box[:,2]*box[:,3]
    edge=np.min(np.minimum(box[:,:2],256-box[:,:2])-box[:,2:]/2,1).round()
    size=np.array(SIZES)[np.searchsorted([256,1024,4096],area,side='right')]
    sub=np.array(['Tiny-1','Tiny-2','Tiny-3','Tiny-4','other'])[np.searchsorted([16,64,144,256],area,side='right')]
    meta=dict(image=[stem]*n,id=np.arange(n),density=den,count=n,size=size,sub=sub,edge=edge,
              thin=box[:,2:].min(1).round()<=3,category=np.array(NAMES)[gt[:,0].astype(int)],area=area)
    b,c,lev=x['b'].astype(float),x['cls'],x['level']
    j,d=matrices(gt,b)
    same=c==gt[:,0,None]
    best=j.argmax(1)
    hit=j>=.5
    first_hit=first(hit)
    meta.update(first=first_hit,correct=first(hit&same),best_level=lev[best],best_rank=best+1,
                best_score=x['conf'][best],correct_low=((x['conf']<.25)&hit&same).any(1))
    values,counts={},{}
    def add(k,idx):
        values[k],counts[k]=summarize(gt,b[idx],c[idx],x['conf'][idx],j[:,idx],d[:,idx],idx+1)
    layers={k:np.flatnonzero(np.isin(lev,v)) for k,v in SCALES.items()}
    for k,idx in layers.items():
        add(k,idx)
        if len(k)==2:
            for budget in (50,100,200,300):
                add(k+'_'+str(budget),idx[:budget])
            layer=int(k[-1])
            add(k+'_selected',idx[idx<300])
            pred=b[idx[j[:,idx].argmax(1)]]*256
            for field,z in errors(box,pred).items():
                meta[f'post{layer}_{field}']=z
    for k in ('q_'+q for q in ['Q0']+['Q'+str(i) for i in range(1,11)]+['Z','Percentile','Floor','NMS']+ORACLE):
        if k in x:
            idx=x[k]
            add(k,idx)
            meta[k+'_swaps']=int((idx>=300).sum())
    for k in [k for k in x if k.startswith('d_')]:
        y=x[k].astype(float)
        for name,yy in [(k,y),(k+'_filtered',y[y[:,4:].max(1)>.25])]:
            bb=yy[:,:4]
            values[name],counts[name]=summarize(gt,bb,yy[:,4:].argmax(1),yy[:,4:].max(1),
                        *matrices(gt,bb),np.full(len(bb),np.nan))
    for key,ids in [('best',best),('nearest',d.argmin(1)),('first',np.maximum(first_hit-1,0))]:
        pred=b[ids]*256
        if key=='first':
            pred[first_hit==0]=np.nan
        for field,z in errors(box,pred).items():
            meta[key+'_'+field]=z
    return pd.DataFrame(meta),values,counts,den

def groups(g):
    yield 'All',np.ones(len(g),bool)
    for key,cats in [('density',DENS),('size',SIZES),('sub',[f'Tiny-{i}' for i in range(1,5)]),('category',NAMES)]:
        for k in cats:
            yield k,g[key].values==k
    yield 'GE60',g['count'].values>=60
    yield 'TinyEdge',(g['size'].values=='Tiny')&(g.edge.values==0)
    yield 'TinyInterior',(g['size'].values=='Tiny')&(g.edge.values>4)

def save(out,name,rows):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.9g')

def tables(g,v,counts,den,out):
    data,query,oracle,replace,exclusive,complement=[],[],[],[],[],[]
    gt_masks=list(groups(g))
    for k,m in v.items():
        for group,sel in gt_masks:
            if k.startswith(('q_','d_')) and group not in ('All','Tiny','GE60','Dense','Very Dense','Normal'):
                continue
            total=int(sel.sum())
            vals=m[sel]
            row=dict(stage=k,group=group,gt=total,missed=total-int(vals[:,1].sum()))
            row.update(zip(MET,np.nanmean(vals,axis=0) if total else [np.nan]*len(MET)))
            if group in ['All',*DENS,'GE60']:
                im=np.ones(len(den),bool) if group=='All' else np.isin(den,DENS[2:]) if group=='GE60' else den==group
                num,fg,u,one,ng=counts[k][im].sum(0)
                assert ng==total
                row.update(images=im.sum(),candidates=num,fg=fg,unique=u,one=one,
                           one_R=one/ng if ng else np.nan,dup=(fg-u)/fg if fg else np.nan,
                           utilization=u/num if num else np.nan)
            if not k.startswith(('q_','d_')):
                data.append(row)
                continue
            q=k.split('_')[1]
            base=v[k.replace('_'+q,'_Q0')][sel,1].astype(bool)
            cur=vals[:,1].astype(bool)
            gained=~base&cur
            lost=base&~cur
            added=(v['q_'+q][sel,1]>0)&(v['q_Q0'][sel,1]==0)
            end=v['d_'+q][sel,1]>0 if 'd_'+q in v else None
            row.update(lost=lost.sum(),gained=gained.sum(),net=gained.sum()-lost.sum(),
                       retained_added=(added&end).sum() if end is not None else np.nan,
                       new_final=(added&end&(v['d_Q0'][sel,1]==0)).sum() if end is not None else np.nan)
            (query if q not in ORACLE else replace if q.startswith('R') else oracle).append(row)
            if q=='Q0':
                for target in [replace,oracle]:
                    target.append(dict(row,stage=k.replace('Q0','O0')))
    for name,rows in [('scale_coverage',data),('query_allocation',query),('oracle_analysis',oracle),('query_replacement',replace)]:
        save(out,name,rows)
    for threshold,col in [(.5,1),(.75,2)]:
        for group,sel in gt_masks:
            if not sel.any():continue
            raw,selected=[sum((v[f'P{i}'+suffix][sel,col].astype(int)<<(i-3)) for i in (3,4,5)) for suffix in ('','_selected')]
            assert (raw>0).sum()==v['All'][sel,col].sum()
            assert (selected>0).sum()==v['q_Q0'][sel,col].sum()
            for code in range(8):
                flag=raw==code
                exclusive.append(dict(group=group,threshold=threshold,mask=code,
                        set='+'.join(f'P{i+3}' for i in range(3) if code&(1<<i)) or 'None',
                        gt=sel.sum(),count=flag.sum(),share=flag.mean(),selected_count=(selected==code).sum(),
                        lost=(flag&(selected==0)).sum() if code else 0,
                        lost_rate=(selected[flag]==0).mean() if code and flag.any() else np.nan))
            for l in range(3):
                yes=(raw&(1<<l))>0
                ok=(selected&(1<<l))>0
                complement.append(dict(group=group,threshold=threshold,layer=f'P{l+3}',gt=sel.sum(),
                          covered=yes.sum(),unique=(raw==1<<l).sum(),shared=(yes&(raw!=1<<l)).sum(),
                          overlap_rate=(raw[yes]!=1<<l).mean() if yes.any() else np.nan,
                          retained=ok.sum(),retention=ok.sum()/yes.sum() if yes.any() else np.nan))
    save(out,'scale_exclusive_coverage',exclusive)
    save(out,'scale_complementarity',complement)
    g['loss']=g['all50']-g['top50']
    for name,cols in [('size_density',['size','density']),('size_class',['size','category']),
                      ('density_class',['density','category']),('joint',['size','density','category']),
                      ('joint_edge',['size','density','category','touch'])]:
        agg=g.groupby(cols).agg(gt=('id','size'),images=('image','nunique'),
                **{k:(k,'mean') for k in ('all50','top50','loss','final50','class_filtered','best_iou','best_rank')})
        save(out,name+'_analysis',agg.reset_index())
    miss=g[g.loss==1].copy()
    miss['band']=pd.cut(miss['first'],[300,600,900,9000],labels=['301-600','601-900','901+'])
    save(out,'missed_gt_ranking',miss[['image','id','category','size','density','best_level','best_rank','best_score',
                                        'best_iou','first','band','correct','correct_low','final50']])

def detail(g,out):
    err,bound,anchors,masks=[],[],[],[]
    box=g[['x','y','w','h']].values
    vals=geometry(box)
    for group,sel in groups(g):
        if not sel.any(): continue
        a=g[sel]
        for label,mask in [('All',np.ones(len(a),bool)),('Touch',a.edge==0),('Within2',a.edge<=2),
                           ('Within4',a.edge<=4),('Interior',a.edge>4),('NonTouch',a.edge>0),
                           ('Thin',a.thin),('Regular',~a.thin),('InteriorRegular',(a.edge>4)&~a.thin)]:
            z=a[mask]
            if len(z)==0: continue
            bound.append(dict(group=group,subset=label,gt=len(z),miss=(z.all50==0).sum(),all50=z.all50.mean(),
                              top50=z.top50.mean(),final50=z.final50.mean(),class_filtered=z.class_filtered.mean()))
            pre=vals['0.05'][z.index]
            un=vals['unmasked'][z.index]
            masks.append(dict(group=group,subset=label,gt=len(z),valid=(pre>=.5).sum(),unmasked=(un>=.5).sum(),
                    lost50=((un>=.5)&(pre<.5)).sum(),lost30=((un>=.3)&(pre<.3)).sum(),improved=(un>pre+1e-10).sum(),
                    p3_lost50=((vals['unmasked3'][z.index]>=.5)&(vals['P3']['iou'][z.index]<.5)).sum()))
            if label not in ('All','Touch','Interior','Thin','Regular'):continue
            for choice in ['best','nearest','first']:
                for sample,batch in [('all',z),('miss',z[z.all50==0])]:
                    part=batch.filter(regex='^'+choice+'_').drop(columns=[choice+'_'+k for k in ('score','rank','level')],errors='ignore')
                    part.columns=part.columns.str.removeprefix(choice+'_')
                    part=part.dropna(subset=['iou'])
                    if len(part):
                        err.append(dict(group=group,subset=label,choice=choice,sample=sample,gt=len(batch),n=len(part),
                                        **part.mean().to_dict(),center_rescue=((part.iou<.5)&(part.fix_center>=.5)).sum(),
                                        wh_rescue=((part.iou<.5)&(part.fix_wh>=.5)).sum(),
                                        both=((part.iou<.5)&(part.fix_wh>=.5)&(part.fix_center>=.5)).sum()))
        for k,v in vals.items():
            if k.startswith('unmasked'):continue
            if k.startswith('P'):
                for stage,source in [('anchor',v),('regressed',{f:a['post'+k[-1]+'_'+f].values for f in ('iou','center','dw','dh')})]:
                    u={f:np.mean(source[f][sel] if stage=='anchor' else source[f]) for f in ('iou','center','dw','dh')}
                    j=v['iou'][sel] if stage=='anchor' else source['iou']
                    anchors.append(dict(group=group,gt=len(a),scale=k,stage=stage,side=12.8*2**(int(k[-1])-3),
                            area_ratio=v['area_ratio'][sel].mean(),cov50=np.mean(j>=.5),**u))
            else:
                anchors.append(dict(group=group,gt=len(a),scale=k,stage='grid',iou=v[sel].mean(),cov50=np.mean(v[sel]>=.5)))
    for k,rows in [('tiny_localization_error',err),('boundary_analysis',bound),('anchor_scale_analysis',anchors),
                   ('anchor_valid_mask_analysis',masks)]:
        save(out,k,rows)


def analysis(files,out):
    start=time.time()
    vals,counts=defaultdict(list),defaultdict(list)
    meta,densities,ops=[],[],[]
    for idx,f in enumerate(files):
        with np.load(f) as z:
            x=dict(z)
        df,v,c,den=image(x,f.stem)
        df[['x','y','w','h']]=x['gt'][:,1:]*256
        for k in v:
            vals[k].append(v[k].astype('f'))
            counts[k].append(c[k])
        for k in [name for name in x if name.startswith('q_')]:
            ids=x[k]
            ops.append(dict(image=f.stem,method=k[2:],swaps=int((ids>=300).sum()),
                            **{f'P{l}':int((x['level'][ids]==l).sum()) for l in (3,4,5)}))
        meta.append(df)
        densities.append(den)
        if idx%250==0:print(idx,time.time()-start,flush=True)
    vals={k:np.concatenate(v) for k,v in vals.items()}
    counts={k:np.stack(v) for k,v in counts.items()}
    g=pd.concat(meta,ignore_index=True)
    for name,k,col in [('all50','All',1),('top50','q_Q0',1),('final50','d_Q0',1),('class_filtered','d_Q0_filtered',3)]:
        g[name]=vals[k][:,col]
    g['touch']=g.edge==0
    g['loss']=g.all50-g.top50
    if len(files)==2523:
        assert len(g)==59872
    save(out,'per_image_selection',ops)
    budget=pd.DataFrame(ops).groupby('method').agg({'image':'size','swaps':['sum','mean','max'],'P3':'sum','P4':'sum','P5':'sum'})
    budget.columns=['images','total_swaps','avg_swaps','max_swaps','P3','P4','P5']
    normal=budget.index.isin(ORACLE)
    save(out,'selected_budget',budget[~normal].reset_index())
    save(out,'oracle_budget',budget[normal].reset_index())
    save(out,'per_gt',g)
    np.savez(out/'gt_by_stage.npz',**vals)
    tables(g,vals,counts,np.array(densities),out)
    detail(g,out)
    print('coverage seconds',time.time()-start,flush=True)

def formal(files,out,main):
    from evaluation import Validator,detection
    start=time.time()
    methods=DECODE+(ORACLE if main else [])
    stats=defaultdict(list)
    gt,clocks=[],[]
    validator=Validator()
    for i,f in enumerate(files):
        with np.load(f) as z:
            truth=z['gt']
            gt.append(truth)
            clocks.append([float(z['native_ms']),*z['decoder_ms']])
            for k in methods:
                stats[k].append(validator.scoring(truth,z['d_'+k],verify=(k=='Q0')))
        if i%300==0:print(i,time.time()-start,flush=True)
    timing=np.median(np.array(clocks),axis=0)
    result=[]
    for i,k in enumerate(methods):
        metrics=detection(gt,stats.pop(k))
        result.append(dict(method=k,images=len(files),native_ms=timing[0],decoder_ms=timing[i+1],**metrics))
        print(k,metrics['AP50_95'],flush=True)
    save(out,'query_allocation_decoder',result[:len(DECODE)])
    if main:
        save(out,'oracle_decoder',[dict(result[0],method='O0'),*result[len(DECODE):]])
    print('eval seconds',time.time()-start,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='continuous',choices=list(HASH))
    p.add_argument('--debug',action='store_true')
    p.add_argument('--out',type=type(OUT),default=OUT)
    p.add_argument('--stage',choices=['coverage','ap','scores','control','all'],default='all')
    a=p.parse_args()
    root=a.out/a.model
    folder=root/('debug' if a.debug else 'images')
    files=sorted(folder.glob('fold2_*.npz'))
    assert len(files)>=5 if a.debug else len(files)==2523
    out=root/('checks' if a.debug else 'tables')
    out.mkdir(exist_ok=True)
    for k in ['coverage','ap','scores','control']:
        if a.stage not in (k,'all'): continue
        start=time.time()
        if k=='coverage':analysis(files,out)
        if k=='ap':formal(files,out,a.model=='continuous')
        if k=='scores':
            from inference_stats import scores
            scores(files,out)
        if k=='control':
            from inference_stats import control,masks
            control(out,a.model)
            masks(out)
        (out/(k+'.json')).write_text(json.dumps(dict(seconds=time.time()-start,images=len(files))))

if __name__=='__main__':
    main()
