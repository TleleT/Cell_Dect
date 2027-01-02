"""D1 只读提取；CPU 兼容导入仅限未使用的 MAC 全局常量。"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'audit')]
import cv2,numpy as np, pandas as pd,torch
from pannuke import NAMES,read_pair
from selection import policies,oracle,matrices,flags,DECODE,ORACLE
HASH={'continuous':'67f003abf764f1a0d511e26914f2fe390080e351f879b81163b92436f99d3434',
      'previous':'0d69a61b05eeff21f3160660b6281d24bb8edbd138a1d791dd7c416e037dabb2'}
F=['iou30','iou50','iou75','class50','center12']

def imports():
    orig=torch.nn.Parameter.cuda
    def cpu_mac(self,*a,**kw):
        if sys._getframe(1).f_code.co_filename.endswith('/MAC.py'):
            return self
        return orig(self,*a,**kw)
    with patch.object(torch.nn.Parameter,'cuda',cpu_mac):
        import ultralytics
    assert Path(ultralytics.__file__).resolve()==ROOT/'ultralytics/__init__.py'
    return ultralytics

class Probe:
    def __init__(self,model):
        self.model=model
        self.h=h=model.model[-1]
        assert h.nc==5 and h.num_queries==300 and not h.learnt_init_query and not h.training
        self.hooks=[h.enc_score_head.register_forward_hook(self.scores),
                    h.decoder.register_forward_pre_hook(self.decoder)]
    def scores(self,m,x,y):
        self.features,self.logits=x[0],y
    def decoder(self,m,x):
        self.inputs=x
    def close(self):
        for handle in self.hooks:
            handle.remove()

    def decode(self,idx):
        h=self.h
        feature=self.features[:,idx]
        ref=h.enc_bbox_head(feature)+self.anchors[:,idx]
        b,s=h.decoder(feature,ref,*self.inputs[2:])
        return ref,torch.cat((b[0,0],s[0,0].sigmoid()),-1)

    @torch.inference_mode()
    def image(self,img,gt,main):
        h=self.h
        dev=next(h.parameters()).device
        def sync():
            if dev.type=='cuda':
                torch.cuda.synchronize(dev)
            return time.perf_counter()
        x=torch.from_numpy(cv2.resize(img,(640,640))[:,:,::-1].copy()).permute(2,0,1)[None].to(dev).float()/255
        t=sync()
        y,raw=self.model(x)
        native_ms=(sync()-t)*1000
        shapes=self.inputs[3]
        self.anchors,mask=h._generate_anchors(shapes,device=dev)
        valid=mask.flatten().cpu().numpy()
        assert valid.sum()==8084
        logit,cls=self.logits[0].max(-1)
        idx=torch.topk(self.logits.max(-1).values,300,dim=1).indices[0]
        ref,original=self.decode(idx)
        torch.testing.assert_close(self.inputs[0],self.features[:,idx])
        torch.testing.assert_close(ref,self.inputs[1])
        torch.testing.assert_close(ref.sigmoid(),raw[2])
        torch.testing.assert_close(self.logits[:,idx],raw[3])
        torch.testing.assert_close(original,y[0])
        order=np.argsort(-logit.cpu().numpy(),kind='stable')
        order=order[valid[order]]
        assert set(order[:300])==set(idx.tolist())
        ids=torch.as_tensor(order,device=dev)
        level=np.repeat([3,4,5],[h*w for h,w in shapes])[order]
        b=(h.enc_bbox_head(self.features)+self.anchors).sigmoid()[0,ids].cpu().numpy()
        torch.testing.assert_close(torch.from_numpy(b[:300]),
                                    raw[2][0].cpu()[np.argsort(idx.cpu().numpy())[np.searchsorted(np.sort(order[:300]),order[:300])]],atol=1e-5,rtol=1e-4)
        l=logit[ids].cpu().numpy()
        c=cls[ids].cpu().numpy().astype('u1')
        conf=logit[ids].sigmoid().cpu().numpy()
        plans,ranks=policies(level,l,b)
        plans['Q0']=np.argsort(order)[np.searchsorted(np.sort(order),idx.cpu().numpy())]
        j,_=matrices(gt,b.astype(float))
        if main:
            plans.update(oracle(j,gt[:,0,None]==c))
        for q in plans.values():
            assert len(q)==len(set(q))==300 and q.min()>=0 and q.max()<len(order)
        dec={}
        times=[]
        for name in DECODE+(ORACLE if main else []):
            t=sync()
            q=ids[torch.as_tensor(plans[name],device=dev)]
            _,pred=self.decode(q)
            times.append((sync()-t)*1000)
            if name=='Q0':
                torch.testing.assert_close(pred,y[0])
            dec[name]=pred.cpu().numpy()
        best=j.max(0) if len(gt) else np.zeros(len(b))
        match=np.where(best>0,j.argmax(0) if len(gt) else -1,-1)
        return dict(gt=gt,b=b,level=level.astype('u1'),index=order.astype('u2'),rank=ranks,logit=l,conf=conf,
                    cls=c,iou=best.astype('f'),match=match.astype('i2'),native_ms=native_ms,decoder_ms=times,
                    **{'q_'+k:v.astype('u2') for k,v in plans.items()},**{'d_'+k:v for k,v in dec.items()})

def check(x,reference):
    gt=x['gt']
    y=x['d_Q0']
    idx=x['q_Q0']
    if not len(gt):
        return 0
    stages={'all':flags(gt,x['b'].astype(float),x['cls']),
            'native':flags(gt,x['b'][idx].astype(float),x['cls'][idx]),
            'final':flags(gt,y[:,:4].astype(float),y[:,4:].argmax(1))}
    keep=y[:,4:].max(1)>.25
    stages['filtered']=flags(gt,y[keep,:4].astype(float),y[keep,4:].argmax(1))
    diffs=0
    for name,v in stages.items():
        ref=reference[[name+'_'+f for f in F]].values
        diffs+=np.count_nonzero(ref!=v)
    return diffs

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=list(HASH),default='continuous')
    p.add_argument('--weights',type=Path)
    p.add_argument('--device',default='cpu')
    p.add_argument('--data',type=Path,default=ROOT/'datasets/PanNuke')
    p.add_argument('--out',type=Path,default=ROOT/'runs/audit/D1')
    p.add_argument('--debug',type=int,default=0)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--parts',type=int,default=1)
    p.add_argument('--threads',type=int,default=2)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(1)
    tag='pannuke_rtdetr_r18_b0'+('_continuous' if a.model=='continuous' else '')
    pt=a.weights or ROOT/'runs/train'/tag/'weights/best.pt'
    old=ROOT/'runs/audit'/tag
    sha=hashlib.sha256(pt.read_bytes()).hexdigest()
    assert sha==HASH[a.model]==json.loads((old/'settings.json').read_text())['weights_sha256']
    tab=pd.read_csv(old/'gt_coverage.csv')
    assert len(tab)==59872
    ref=tab.groupby('image',sort=False)
    paths=sorted((a.data/'images/val').glob('*.jpg'))
    assert len(paths)==2523
    if a.debug:
        chosen=[tab[tab.density==g].image.iloc[0] for g in ('Normal','Dense','Very Dense')]
        chosen+=[next(f.name for f in paths if f.name not in ref.groups),tab[(tab.x-tab.w/2==0)&(tab['size']=='Tiny')].image.iloc[0]]
        paths=list(dict.fromkeys([paths[0].parent/f for f in chosen]+paths))[:max(a.debug,5)]
    out=a.out/a.model/('debug' if a.debug else 'images')
    out.mkdir(parents=True,exist_ok=True)
    ul=imports()
    net=ul.RTDETR(str(pt)).model.float().to(a.device).eval()
    assert [net.names[i] for i in range(5)]==NAMES
    probe=Probe(net)
    start=time.time()
    diffs=count=0
    print(a,sha,ul.__file__,flush=True)
    try:
        for path in paths[a.shard::a.parts]:
            dst=out/(path.stem+'.npz')
            if dst.exists() and not a.debug:
                with np.load(dst) as oldfile:
                    assert oldfile['sha']==sha
                    diffs+=int(oldfile['diff'])
                count+=1
                continue
            img,gt=read_pair(path,a.data/'labels/val'/(path.stem+'.txt'))
            x=probe.image(img,gt,a.model=='continuous')
            assert all(np.isfinite(z).all() for z in x.values())
            diff=check(x,ref.get_group(path.name) if len(gt) else None)
            diffs+=diff
            tmp=dst.with_suffix('.tmp.npz')
            np.savez(tmp,**x,sha=sha,diff=diff)
            tmp.replace(dst)
            count+=1
            if a.debug or count%50==0:
                print(path.name,len(gt),count,round(time.time()-start,2),'flag differences',diffs,flush=True)
            if a.debug and diff:
                raise ValueError('Q0 与 B0 逐 GT 标记差异')
    finally:
        probe.close()
    info=dict(model=a.model,sha=sha,device=a.device,flags_different=int(diffs),images=count,seconds=time.time()-start,
              pid=os.getpid(),peak_cuda=torch.cuda.max_memory_allocated() if a.device!='cpu' else 0,
              commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (out/f'part{a.shard}.json').write_text(json.dumps(info,indent=2))
    print(info)

if __name__=='__main__':
    main()
