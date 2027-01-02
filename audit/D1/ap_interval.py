"""Q10 对 Q0 的探索性整图配对区间，保留原始并列次序。"""
import sys,time
import numpy as np
import pandas as pd
from evaluation import Validator,compute_ap
from run_d1 import ROOT

def resample(truth,stats,weights,tiny=False):
    hit,conf,cls,flag=(np.concatenate(x) for x in zip(*stats))
    image=np.repeat(np.arange(len(truth)),300)
    order=np.argsort(-conf,kind='stable' if tiny else None)
    if tiny:
        order=order[flag[order]>=0]
        hit=(flag[:,None]==1)
        truth=[x[x[:,3]*x[:,4]*65536<256] for x in truth]
    classes=np.unique(np.concatenate(truth)[:,0])
    values=np.zeros((len(weights),hit.shape[1]))
    for k in classes:
        ids=order[cls[order]==k]
        images=image[ids]
        num=weights@np.array([(z[:,0]==k).sum() for z in truth])
        correct=hit[ids].astype(np.int8)
        for b,w in enumerate(weights):
            if not num[b]: continue
            # 逐整图重复有序匹配标志，不拆分目标。召回/精度与原始 compute_ap 一致。
            mask=np.repeat(correct,w[images],axis=0)
            if not len(mask):continue
            denom=np.arange(1,len(mask)+1)
            for col,y in enumerate(mask.T):
                tp=np.cumsum(y)
                values[b,col]+=compute_ap(tp/num[b],tp/denom)[0]/len(classes)
    return values

def main():
    start=time.time()
    root=ROOT/'runs/audit/D1'/sys.argv[1]
    debug='--debug' in sys.argv
    out=root/('checks' if debug else 'tables')
    files=sorted((root/('debug' if debug else 'images')).glob('*.npz'))
    assert debug or len(files)==2523
    rng=np.random.default_rng(3407)
    n=len(files)
    w=np.vstack([np.ones(n,int),rng.multinomial(n,np.ones(n)/n,size=3 if debug else 300)])
    ref=pd.read_csv(out/'query_allocation_decoder.csv').set_index('method')
    v=Validator()
    scores={}
    for name in ['Q0','Q10']:
        gt,stats=[],[]
        for f in files:
            with np.load(f) as z:
                g=z['gt']
                gt.append(g)
                stats.append(v.scoring(g,z['d_'+name]))
        ap=resample(gt,stats,w)
        tiny=resample(gt,stats,w,True)
        scores[name]=np.column_stack([ap[:,0],ap.mean(1),tiny[:,0]])
        print(name,scores[name][0],time.time()-start,flush=True)
        np.testing.assert_allclose(scores[name][0],ref.loc[name,['AP50','AP50_95','Tiny_AP50']].to_numpy(float),atol=2e-7)
    diff=scores['Q10']-scores['Q0']
    rows=[]
    for i,key in enumerate(['AP50','AP50_95','Tiny_AP50']):
        lo,hi=np.percentile(diff[1:,i],[2.5,97.5])
        rows.append(dict(metric=key,draws=len(w)-1,delta=diff[0,i],low=lo,high=hi))
    pd.DataFrame(rows).to_csv(out/'q10_bootstrap.csv',index=False)
    print(rows)

if __name__=='__main__':main()
