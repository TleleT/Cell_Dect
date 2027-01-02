"""冻结连续版教师，按图重放，训练与验证分目录存储。"""
import sys,os,time,json,hashlib,subprocess,shutil
from pathlib import Path
E=Path(__file__).resolve().parents[1]
R=E.parents[1]
sys.path[:0]=list(map(str,[R,R/'audit',R/'audit/D1']))
import torch,numpy as np,pandas as pd,cv2
from run_d1 import Probe,imports,read_pair,HASH
U=imports()
from ultralytics.nn.extra_modules.sduqs import ScaleConditionedDecoderUtilityHead as Head,select
from ultralytics.utils.metrics import bbox_iou
A=R/'runs/audit/A1'
T=R/'runs/train/A1_R18_SDUQS_Prototype'
D=R/'datasets/PanNuke'
W=R/'runs/train/pannuke_rtdetr_r18_b0_continuous/weights/best.pt'
SHA=HASH['continuous']
dev='cuda'
torch.set_num_threads(2)
cv2.setNumThreads(0)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def paths(split):return sorted((D/'images'/split).glob('*.jpg'))
def label(p):return D/'labels'/p.parent.name/(p.stem+'.txt')
def data(p):
    im,g=read_pair(p,label(p))
    x=torch.from_numpy(cv2.resize(im,(640,640))[:,:,::-1].copy()).permute(2,0,1)[None].to(dev).float()/255
    return x,torch.tensor(g,device=dev,dtype=torch.float)
def model():
    assert digest(W)==SHA
    return U.RTDETR(str(W)).model.float().eval().requires_grad_(False).to(dev)
def atomic(x,p):
    tmp=p.with_suffix('.tmp')
    torch.save(x,tmp)
    tmp.replace(p)
def load(p,device='cpu'):return torch.load(p,map_location=device,weights_only=False)
def pool(h,f,z,a,mask,shapes):
    # 前300严格复用原生 topk，尾部稳定排序且排除已选位置
    s=z.amax(-1)
    first=s.topk(300).indices
    rest=s.masked_fill(~mask.view(1,-1),-torch.inf).scatter(1,first,-torch.inf)
    i=torch.cat([first,rest.argsort(dim=1,descending=True,stable=True)[:,:600]],1)
    level=torch.cat([i.new_full((w*t,),k+3) for k,(t,w) in enumerate(shapes)])
    F=f[0,i[0]][None]
    ref=h.enc_bbox_head(F)+a[:,i[0]]
    return F,ref,z[:,i[0]],level[i],i
def replay(probe,x):
    y,raw=probe.model(x)
    h=probe.h
    shapes=probe.inputs[3]
    a,m=h._generate_anchors(shapes,device=x.device)
    out=pool(h,probe.features,probe.logits,a,m,shapes)
    return out,y,raw
def decode(probe,f,r,ids):
    inp=probe.inputs
    b,z=probe.h.decoder(f[0,ids],r[0,ids],inp[2].expand(len(ids),-1,-1),*inp[3:])
    return b[0],z[0]
def supervise(probe,x,g,matcher,check=False):
    (f,r,z,l,i),y,raw=replay(probe,x)
    if check:
        torch.testing.assert_close(f[:,:300],probe.inputs[0])
        torch.testing.assert_close(r[:,:300],probe.inputs[1],atol=2e-5,rtol=1e-4)
        torch.testing.assert_close(z[:,:300],raw[3])
        assert i.unique().numel()==900 and r.isfinite().all()
    # 每个上下文独立一对一匹配，尾部仅保存最后20项
    ids=torch.cat([torch.arange(280,device=dev).expand(30,-1),torch.arange(300,900,device=dev).view(30,20)],1)
    b,d=decode(probe,f,r,ids)
    b=torch.cat([raw[0][0],b])
    d=torch.cat([raw[1][0],d])
    assert b.shape==(31,300,4)
    match=torch.full((31,300),-1,dtype=torch.long)
    if len(g):
        for j in range(31):
            ii,jj=matcher(b[j:j+1],d[j:j+1],g[:,1:],g[:,0].long(),[len(g)])[0]
            match[j,ii]=jj
    def pack(t):return torch.cat([t[0],t[1:,-20:].flatten(0,1)])
    mb=pack(match).to(dev)
    box,prob=pack(b),pack(d).sigmoid()
    gt=torch.cat([g,g.new_zeros(1,5)])[mb]
    hit=(mb>=0)&(prob.argmax(-1)==gt[:,0])
    iou=bbox_iou(box,gt[:,1:],xywh=True).flatten()*(mb>=0)
    Y=torch.stack([iou,hit&(iou>=.5),hit*(iou[:,None]>=torch.arange(10,device=dev)/20+.5).float().mean(1)],1)
    return dict(f=f[0],box=r[0].sigmoid(),prob=z[0].sigmoid(),level=l[0],index=i[0],
                rank=torch.arange(1,901),context=torch.arange(31).repeat_interleave(torch.tensor([300]+[20]*30)),
                dec=box,scores=prob,match=mb,gt=g,correct=hit,Y=Y,observed=torch.ones(900,dtype=torch.bool))
def make_head(k,dim=256,nc=5):
    return Head(0 if k==1 else dim,nc,emb=0 if k in (1,2) else 8).to(dev)
def inputs(d):return [d[k] for k in ('f','box','prob','level')]
@torch.no_grad()
def generate(debug=False):
    start=time.time()
    assert shutil.disk_usage(A).free>5e9
    net=model()
    pr=Probe(net)
    matcher=net.init_criterion().matcher
    bn=[t.clone() for t in net.buffers()]
    seq=paths('train')
    val=paths('val')
    assert (len(seq),len(val))==(2656,2523)
    if debug:
        sizes=[len(label(p).read_text().splitlines()) for p in seq]
        groups={'check':[seq[np.argmin(sizes)],seq[np.argmax(sizes)],seq[2]]}
        assert min(sizes)==0 and max(sizes)>=100
    else:
        groups={'train':seq,'val':list(np.random.default_rng(0).choice(val,128,replace=False))}
    for split,files in groups.items():
        path=A/'cache'/split
        path.mkdir(exist_ok=True)
        manifest=dict(sha=SHA,source='PanNuke/'+split,logic=[digest(t) for t in [__file__,R/'audit/D1/run_d1.py',R/'ultralytics/models/utils/ops.py',R/'ultralytics/nn/modules/head.py']],shape=[900,256],replay=[280,20,30],files=[p.name for p in files])
        meta=path/'meta.json'
        if meta.exists():
            assert all(json.loads(meta.read_text())[k]==v for k,v in manifest.items())
        else:
            meta.write_text(json.dumps(dict(**manifest,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())))
        total=0
        for n,p in enumerate(files):
            dst=path/(p.stem+'.pt')
            sig=digest(p)+digest(label(p))
            if dst.exists() and not debug:
                d=load(dst)
                assert d['sig']==sig
            else:
                x,g=data(p)
                d=supervise(pr,x,g,matcher,debug or n==0)
                d={k:v.cpu() for k,v in d.items()}
                assert all(t.isfinite().all() for t in d.values())
                atomic(dict(**d,sig=sig,image=p.stem),dst)
            total+=len(d['gt'])
            if n%100==0 or n==len(files)-1:print(split,n+1,total,round(time.time()-start,2),torch.cuda.max_memory_allocated(),flush=True)
        if split=='train':assert total==63218
    assert all(torch.equal(t,u) for t,u in zip(bn,net.buffers())) and all(p.grad is None for p in net.parameters())
    pr.close()
    return groups
def check():
    files=generate(True)['check']
    d=[load(A/'cache/check'/(p.stem+'.pt')) for p in files]
    batch={k:torch.stack([r[k] for r in d]).to(dev) for k in ('f','box','prob','level','Y','observed')}
    h=make_head(3)
    opt=torch.optim.AdamW(h.parameters())
    old=h.net[0].weight.detach().clone()
    y=h(*inputs(batch)).squeeze(-1)
    m=batch['observed']
    m[:,899]=False
    torch.nn.functional.binary_cross_entropy_with_logits(y[m],batch['Y'][...,2][m]).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in h.parameters())
    opt.step()
    assert not torch.equal(old,h.net[0].weight)
    s=batch['prob'].amax(-1)
    base=torch.arange(300,device=dev).expand(3,-1)
    for kw in [dict(alpha=0),dict(limit=0)]:
        assert torch.equal(select(s,y.sigmoid(),**kw)[0],base)
    u=torch.zeros_like(s)
    u[0,500:]=1
    idx=select(s,u,alpha=1)[0]
    assert idx[0,280]==500 and torch.equal(idx[1:],base[1:])
    assert all(t.unique().numel()==300 for t in idx)
    h2=make_head(3)
    h2.load_state_dict(h.state_dict())
    assert torch.equal(h(*inputs(batch)),h2(*inputs(batch)))
    print('PASS',y.shape,sum(p.numel() for p in h.parameters()))
if __name__=='__main__':
    if 'check' in sys.argv:check()
    else:generate()
