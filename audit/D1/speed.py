"""额外计时子集，仅在临时上下文中替换候选获取函数，退出后恢复。"""
from contextlib import contextmanager
import time
import numpy as np
from run_d1 import ROOT,imports,sys,torch,cv2,pd
from selection import DECODE,policies

@contextmanager
def route(h,name):
    def select(feats,shapes,dn_embed,dn_bbox):
        anchors,valid=h._generate_anchors(shapes,device=feats.device)
        features=h.enc_output(valid*feats)
        logits=h.enc_score_head(features)
        scores=logits[0].amax(-1).numpy()
        order=np.argsort(-scores,kind='stable')
        order=order[valid.flatten().numpy()[order]]
        levels=np.repeat([3,4,5],[u*v for u,v in shapes])[order]
        b=(h.enc_bbox_head(features)+anchors).sigmoid()[0,order].numpy() if name=='NMS' else None
        if name=='NMS':
            ids=policies(levels,scores[order],b)[0][name]
        elif name=='Z':
            z=scores[order].copy()
            for p in (3,4,5):
                v=z[levels==p]
                z[levels==p]=(v-v.mean())/max(v.std(),1e-8)
            ids=np.sort(np.argsort(-z,kind='stable')[:300])
        else:
            from selection import QUOTAS
            q=QUOTAS[int(name[1:])-1]
            ids=np.sort(np.concatenate([np.flatnonzero(levels==p)[:k] for p,k in zip((3,4,5),q)]))
        sel=order[ids]
        f=features[:,sel]
        ref=h.enc_bbox_head(f)+anchors[:,sel]
        return f,ref,ref.sigmoid(),logits[:,sel]
    if name!='Q0':
        assert '_get_decoder_input' not in vars(h)
        h._get_decoder_input=select
    try:
        yield
    finally:
        if name!='Q0':
            del h._get_decoder_input

@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    tag=sys.argv[1]
    root=ROOT/'runs/audit/D1'/tag
    net='pannuke_rtdetr_r18_b0'+('_continuous' if tag=='continuous' else '')
    model=imports().RTDETR(str(ROOT/'runs/train'/net/'weights/best.pt')).model.float().eval()
    times=[]
    folder=root/('debug' if '--debug' in sys.argv else 'images')
    files=sorted(folder.glob('*.npz'))
    for i,idx in enumerate(np.linspace(0,len(files)-1, min(32,len(files)),dtype=int)):
        f=files[idx]
        img=cv2.imread(str(ROOT/'datasets/PanNuke/images/val'/(f.stem+'.jpg')))
        x=torch.from_numpy(cv2.resize(img,(640,640))[:,:,::-1].copy()).permute(2,0,1)[None].float()/255
        with np.load(f) as z:
            for name in np.roll(DECODE,i):
                with route(model.model[-1],name):
                    t=time.perf_counter()
                    y=model(x)[0][0]
                    ms=(time.perf_counter()-t)*1e3
                torch.testing.assert_close(y,torch.from_numpy(z['d_'+name]),atol=1e-5,rtol=1e-4)
                if i>=2:
                    times.append(dict(method=name,image=f.stem,ms=ms))
    df=pd.DataFrame(times)
    dest=root/('checks' if '--debug' in sys.argv else 'tables')
    df.groupby('method').ms.agg(['size','median','mean','std']).to_csv(dest/'timing.csv')
    print(df.groupby('method').ms.median())

if __name__=='__main__':
    run()
