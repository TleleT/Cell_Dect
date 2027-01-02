"""复用本地验证器，Tiny 独立按面积忽略规则匹配。"""
from types import SimpleNamespace
import numpy as np
import torch
from run_d1 import imports, NAMES
imports()
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.utils.metrics import ap_per_class,box_iou,compute_ap
from ultralytics.utils.ops import xywh2xyxy

class Validator(RTDETRValidator):
    def __init__(self):
        self.iouv=torch.linspace(.5,.95,10)
        self.args=SimpleNamespace(imgsz=640,plots=False,save_json=False,save_txt=False,single_cls=False)
        self.device=torch.device('cpu')
        self.niou=10
        self.seen=0
        self.stats=[]

    def scoring(self,gt,y,verify=False):
        pred=self.postprocess((torch.tensor(y[None]),))[0]
        cls=torch.tensor(gt[:,0],dtype=torch.float32)
        b=torch.tensor(gt[:,1:],dtype=torch.float32)
        truth=torch.cat([cls[:,None],xywh2xyxy(b)*256],1)
        px=pred.clone()
        px[:,:4]*=.4
        tp=self._process_batch(px,truth).numpy()
        if verify:
            self.stats.clear()
            self.update_metrics([pred],dict(batch_idx=torch.zeros(len(gt)),cls=cls[:,None],
                                bboxes=b,ori_shape=[(256,256)]))
            assert np.array_equal(self.stats[0][0].numpy(),tp)
        # Tiny AP50 采用置信度顺序、优先非忽略 GT，已匹配的忽略 GT 不再复用。
        iou=box_iou(truth[:,1:],px[:,:4]).numpy()
        p=px.numpy()
        tiny=gt[:,3]*gt[:,4]*65536<256
        eligible=(iou>=.5)&(gt[:,0,None]==p[:,5])
        available=np.ones(len(gt),bool)
        valid_pred=(p[:,2]-p[:,0])*(p[:,3]-p[:,1])<256
        small=np.where(valid_pred,0,-1).astype('i1')
        for i in np.flatnonzero(eligible.any(0)):
            ids=np.flatnonzero(eligible[:,i]&available)
            if len(ids):
                idx=ids[(iou[ids,i]+tiny[ids]).argmax()]
                available[idx]=False
                small[i]=1 if tiny[idx] else -1
        return tp,p[:,4],p[:,5].astype('i1'),small

def detection(truth,stats):
    names=dict(enumerate(NAMES))
    tp,conf,cls,tiny=(np.concatenate(x) for x in zip(*stats))
    gt=np.concatenate(truth)
    def ap(mask,g):
        v=ap_per_class(tp[mask],conf[mask],cls[mask],g[:,0],names=names)
        return v[2],v[3],v[5],v[6]
    p,r,aps,cids=ap(slice(None),gt)
    result=dict(precision=p.mean(),recall=r.mean(),AP50=aps[:,0].mean(),AP75=aps[:,5].mean(),
                AP50_95=aps.mean(),TP50=int(tp[:,0].sum()),one_class_R50=tp[:,0].sum()/len(gt))
    for c,aa in zip(cids,aps):
        result[NAMES[c]+'_AP']=aa.mean()
        result[NAMES[c]+'_AP50']=aa[0]
    dense=np.array([len(z)>=60 for z in truth])
    if dense.any():
        _,dr,da,_=ap(np.repeat(dense,300),np.concatenate([z for z in truth if len(z)>=60]))
        result.update(GE60_R=dr.mean(),GE60_AP=da.mean())
    target=gt[gt[:,3]*gt[:,4]*65536<256,0]
    vals=[]
    for c,num in zip(*np.unique(target,return_counts=True)):
        ids=np.flatnonzero((cls==c)&(tiny>=0))
        pos=tiny[ids[np.argsort(-conf[ids],kind='stable')]].cumsum()
        vals.append(compute_ap(pos/num,pos/np.arange(1,len(pos)+1))[0] if len(pos) else 0.)
    result.update(Tiny_AP50=np.mean(vals),Tiny_R50=(tiny==1).sum()/max(1,len(target)))
    return result
