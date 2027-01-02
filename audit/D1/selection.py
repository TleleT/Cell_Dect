"""只在同一张图像的有效候选排名坐标上操作，索引从零开始。"""
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torchvision.ops import nms
from pannuke import iou,boxes

QUOTAS=[(30,210,60),(60,180,60),(90,165,45),(120,150,30),(150,120,30),
        (100,100,100),(60,240,0),(120,180,0),(30,270,0),(0,300,0)]
DECODE=['Q0','Q2','Q9','Q10','Z','NMS']
ORACLE=['O1','O2','O3','O4']+[f'R{k}' for k in (5,10,20,30,50)]
SCALES={'P3':(3,), 'P4':(4,), 'P5':(5,), 'P34':(3,4), 'P35':(3,5),
        'P45':(4,5), 'All':(3,4,5)}

def matrices(gt,b):
    return iou(gt[:,1:],b), cdist(gt[:,1:3],b[:,:2])*256

def finish(chosen,n):
    keep=np.zeros(n,bool)
    keep[chosen]=True
    keep[np.flatnonzero(~keep)[:300-keep.sum()]]=True
    return np.flatnonzero(keep)

def policies(level,logits,b):
    n=len(b)
    layers=[np.flatnonzero(level==p) for p in (3,4,5)]
    out={'Q0':np.arange(300)}
    ranks=np.empty(n,np.uint16)
    z=np.empty(n)
    pct=np.empty(n)
    for ids in layers:
        ranks[ids]=np.arange(1,len(ids)+1)
        z[ids]=(logits[ids]-logits[ids].mean())/max(logits[ids].std(),1e-8)
        pct[ids]=ranks[ids]/len(ids)
    for i,q in enumerate(QUOTAS,1):
        out['Q'+str(i)]=np.sort(np.concatenate([ids[:k] for ids,k in zip(layers,q)]))
    out['Z']=np.sort(np.argsort(-z,kind='stable')[:300])
    out['Percentile']=np.sort(np.argsort(pct,kind='stable')[:300])
    out['Floor']=finish(np.concatenate([x[:20] for x in layers]),n)
    # 前缀已足够时后续低分框不可能改变贪心 NMS 的前 300 项
    for size in (900,1800,n):
        kept=nms(torch.from_numpy(boxes(b[:size]).astype('f')),
                 -torch.arange(min(n,size),dtype=torch.float32),0.6).numpy()
        if len(kept)>=300:
            break
    out['NMS']=finish(kept[:300],n)
    return out,ranks

def oracle(j,same):
    n=j.shape[1]
    out={}
    for name,thr in [('O1',.5),('O2',.75),('O3',.5),('O4',0)]:
        v=j if name=='O4' else j[:,:900]
        ok=v>=thr if thr else v>0
        if name=='O3':
            ok &= same[:,:900]
        # 每个满足条件的 GT 保留最高 IoU，索引去重后按原始分数补齐
        out[name]=finish(np.unique(np.where(ok,v,-1).argmax(1)[ok.any(1)]),n)
    hit=j>=.5
    original=hit[:,:300]
    missing=~original.any(1) & hit.any(1)
    add=np.unique(j[missing].argmax(1))
    if len(add): add=add[np.argsort(-j[missing][:,add].max(0),kind='stable')]
    counts=original.sum(1)
    remove=[]
    for idx in np.r_[np.flatnonzero(~original.any(0))[::-1],np.flatnonzero(original.any(0))[::-1]]:
        if (counts[original[:,idx]]>1).all():
            remove.append(idx)
            counts-=original[:,idx]
    for k in [5,10,20,30,50]:
        m=min(k,len(add),len(remove))
        ids=np.arange(300)
        ids[remove[:m]]=add[:m]
        out['R'+str(k)]=np.sort(ids)
    return out

def flags(gt,b,cls):
    j,d=matrices(gt,b)
    return np.column_stack([v.any(1) for v in (j>=.3,j>=.5,j>=.75,(j>=.5)&(gt[:,0,None]==cls),d<=12)])
