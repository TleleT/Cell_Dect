"""只在 train 更新，val 固定128张做早停。"""
from extract_supervision import *
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
import yaml
cfg=dict(optimizer='AdamW',lr=.001,weight_decay=.0001,epochs=50,batch=16,seed=0,
         patience=10,eta_min=.00001,scheduler='CosineAnnealingLR',loss='BCEWithLogitsLoss',
         train='PanNuke fold1',validation='fold2 seed=0 n=128',sha=SHA)
def read(split,where):
    path=A/'cache'/split
    meta=json.loads((path/'meta.json').read_text())
    assert meta['sha']==SHA and meta['source']=='PanNuke/'+split and meta['logic'][0]==digest(E/'scripts/extract_supervision.py')
    assert len(meta['files'])==dict(train=2656,val=128)[split]
    out={}
    for j,name in enumerate(meta['files']):
        d=load(path/(Path(name).stem+'.pt'))
        assert d['image']==Path(name).stem
        cls=torch.cat([d['gt'][:,0],torch.tensor([-1.])])[d['match']]
        for k,v in zip(['f','box','prob','level','Y','observed','cls'],inputs(d)+[d['Y'],d['observed'],cls]):
            if not j:out[k]=torch.empty((len(meta['files']),*v.shape),dtype=v.dtype,device=where)
            out[k][j].copy_(v,non_blocking=True)
    return out
def summary(d,split):
    y=d['Y'].cpu().numpy()
    m=d['observed'].cpu().numpy()
    rows=[]
    for key,g in [('all',np.zeros_like(m)),('scale',d['level'].cpu().numpy()),('class',d['cls'].cpu().numpy()),
                  ('rank',np.broadcast_to(np.arange(900)//300+1,m.shape))]:
        for val in np.unique(g):
            z=y[(g==val)&m]
            for j in range(3):
                nz=(z[:,j]>0).sum()
                rows.append([split,key,int(val),j+1,len(z),nz,1-nz/len(z),nz/len(z),z[:,j].mean()])
    return rows
def folder(k):return T if k==3 else T/f'P{k}'
def target(k):return {4:0,5:1}.get(k,2)
@torch.no_grad()
def validate(h,d,j):
    h.eval()
    logits=torch.cat([h(*xs).squeeze(-1) for xs in zip(*(t.split(16) for t in inputs(d)))])
    m=d['observed']
    y=d['Y'][...,j][m]
    z=logits[m]
    diff=z.sigmoid()-y
    p=z.sigmoid().cpu().numpy()
    v=y.cpu().numpy()
    result=dict(val_loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y).item(),
        MAE=diff.abs().mean().item(),MSE=diff.square().mean().item(),
        Spearman=spearmanr(v,p).statistic,PR_AUC=average_precision_score(v>0,p))
    for level in (3,4,5):
        result[f'P{level}_MAE']=diff[d['level'][m]==level].abs().mean().item()
    return result
def train(k,d,v):
    torch.manual_seed(0)
    path=folder(k)
    w=path/'weights'
    w.mkdir(exist_ok=True,parents=True)
    h=make_head(k,d['f'].size(-1),d['prob'].size(-1))
    opt=torch.optim.AdamW(h.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=cfg['eta_min'])
    last,best=w/'last.pt',w/'best.pt'
    run=dict(**cfg,variant=k,label=target(k)+1,parameters=sum(t.numel() for t in h.parameters()),
             cache=[digest(A/'cache'/s/'meta.json') for s in ['train','val']],code=digest(__file__),head=digest(R/'ultralytics/nn/extra_modules/sduqs.py'))
    if (path/'done.json').exists():
        assert load(best)['cfg']==run
        return
    (path/'args.yaml').write_text(yaml.safe_dump(run))
    rows=[]
    bestloss=float('inf')
    wait=0
    if last.exists():
        state=load(last)
        assert state['cfg']==run
        h.load_state_dict(state['head'])
        opt.load_state_dict(state['opt'])
        sch.load_state_dict(state['sch'])
        rows,bestloss,wait=state['rows'],state['min'],state['wait']
    start=time.time()
    for epoch in range(len(rows),50):
        if wait>=10:break
        h.train()
        lr=opt.param_groups[0]['lr']
        losses=[]
        order=torch.randperm(len(d['f']),generator=torch.Generator().manual_seed(epoch)).to(d['f'].device)
        for ids in order.split(16):
            opt.zero_grad(set_to_none=True)
            pred=h(*(t[ids].to(dev) for t in inputs(d))).squeeze(-1)
            y=d['Y'][ids,:,target(k)].to(dev)
            m=d['observed'][ids].to(dev)
            bce=torch.nn.functional.binary_cross_entropy_with_logits(pred,y,reduction='none')
            loss=(bce*m).sum()/m.sum()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        r=dict(variant=k,epoch=epoch+1,lr=lr,train_loss=torch.stack(losses).mean().item(),**validate(h,v,target(k)))
        assert np.isfinite(list(r.values())).all()
        sch.step()
        wait+=1
        if r['val_loss']<bestloss:
            bestloss=r['val_loss']
            wait=0
            atomic(dict(head=h.state_dict(),cfg=run,epoch=epoch+1),best)
        rows.append(r)
        atomic(dict(head=h.state_dict(),cfg=run,opt=opt.state_dict(),sch=sch.state_dict(),rows=rows,min=bestloss,wait=wait),last)
        pd.DataFrame(rows).to_csv(path/'results.csv',index=False)
        print(k,epoch+1,round(losses[-1].item(),5),round(bestloss,6),wait,flush=True)
    h.load_state_dict(load(best)['head'])
    assert abs(validate(h,v,target(k))['val_loss']-bestloss)<1e-6
    pd.DataFrame(rows).to_csv(path/'results.csv',index=False)
    (path/'done.json').write_text(json.dumps(dict(seconds=time.time()-start,peak=torch.cuda.max_memory_allocated(),best=load(best)['epoch'])))
def trained(k):
    h=make_head(k)
    h.load_state_dict(load(folder(k)/'weights/best.pt')['head'])
    return h.eval()
if __name__=='__main__':
    d=read('train','cpu' if os.getenv('STREAM') else dev)
    v=read('val',dev)
    pd.DataFrame(summary(d,'train')+summary(v,'val'),columns='split group value target n nonzero zero_rate positive_rate mean'.split()).to_csv(E/'tables/supervision_statistics.csv',index=False)
    for k in map(int,sys.argv[1:] or [3,2,4,1,5]):train(k,d,v)
