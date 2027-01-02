"""完整验证集，各方案共享编码，重复索引序列共享真实解码结果。"""
from train_sduqs import *
from unittest.mock import patch
variants={**{f'P{i}':(i,{}) for i in range(1,6)},
          'a25':(3,dict(alpha=.25)),'a75':(3,dict(alpha=.75)),'a100':(3,dict(alpha=1.)),
          'r0':(3,dict(limit=0)),'r10':(3,dict(limit=10)),'r20':(3,dict(limit=20)),
          'm0':(3,dict(margin=0)),'m05':(3,dict(margin=.05)),'direct':(3,dict(full=True))}
names=['P0',*variants]
def clock():
    torch.cuda.synchronize()
    return time.perf_counter()
def route(h,head,parts):
    def choose(feats,shapes,*args):
        a,m=h._generate_anchors(shapes,device=dev)
        f=h.enc_output(feats*m)
        z=h.enc_score_head(f)
        t=clock()
        F,r,L,l,i=pool(h,f,z,a,m,shapes)
        t1=clock()
        p=L.sigmoid()
        u=head(F,r.sigmoid(),p,l).squeeze(-1).sigmoid()
        t2=clock()
        ind=select(p.amax(-1),u)[0][0]
        out=F[:,ind],r[:,ind],r[:,ind].sigmoid(),L[:,ind]
        parts.append(np.diff([t,t1,t2,clock()])*1000)
        return out
    return choose
def bench(net,head):
    rows=[]
    for method in ['P0','P3']:
        parts=[]
        times=[]
        torch.cuda.reset_peak_memory_stats()
        for j,p in enumerate(paths('val')[:40]):
            x,_=data(p)
            h=net.model[-1]
            with patch.object(h,'_get_decoder_input',route(h,head,parts) if method=='P3' else h._get_decoder_input):
                start=clock()
                y=net(x)[0][0]
                times.append((clock()-start)*1000)
            expected=load(A/'raw_results'/(p.stem+'.pt'))
            torch.testing.assert_close(y.cpu(),expected['out'][expected['map'][names.index(method)]],atol=.001,rtol=.001)
        ms=np.median(times[10:])
        rows.append([method,ms,1000/ms,torch.cuda.max_memory_allocated(),sum(t.numel() for t in net.parameters())+(19801 if parts else 0),
                     *(np.median(parts[10:],axis=0) if parts else [0]*3)])
    pd.DataFrame(rows,columns='method ms FPS peak_bytes params pool_ms head_ms sort_ms'.split()).to_csv(E/'tables/efficiency.csv',index=False)
@torch.inference_mode()
def run():
    net=model()
    heads={i:trained(i) for i in range(1,6)}
    probe=Probe(net)
    key=[digest(folder(i)/'weights/best.pt') for i in heads]+[digest(__file__),digest(E/'scripts/extract_supervision.py')]
    rows=paths('val')
    assert len(rows)==2523
    start=clock()
    total=0
    for n,p in enumerate(rows):
        path=A/'raw_results'/(p.stem+'.pt')
        sig=key+[digest(p),digest(label(p))]
        if path.exists():
            prev=load(path)
            # 只兼容本轮仅修复日志时钟的已核验版本，权重、图像和生成逻辑均须一致
            old=prev['key'][:]
            if old[5]=='4c1b1ea46f8b8897e59fbeabe6a14ff138a4b9b8f20d6f1e8a01bacaf2256741' and sig[5]==(E/'configs'/'timing_fix.sha256').read_text().strip():
                old[5]=sig[5]
            assert old==sig
            total+=len(prev['gt'])
            continue
        x,g=data(p)
        total+=len(g)
        (f,r,z,l,i),y,raw=replay(probe,x)
        prob=z.sigmoid()
        s=prob.amax(-1)
        u={k:h(f,r.sigmoid(),prob,l).squeeze(-1).sigmoid() for k,h in heads.items()}
        base=torch.arange(300,device=dev)[None]
        ids=[base]
        values=[s]
        for k,kw in variants.values():
            ix,v=select(s,u[k],**kw)
            ids.append(ix)
            values.append(v)
        ids=torch.cat(ids)
        assert torch.equal(ids[names.index('r0')],base[0])
        assert (ids.sort().values.diff(dim=1)>0).all()
        unique,inv=ids.unique(dim=0,return_inverse=True)
        b,c=decode(probe,f,r,unique)
        out=torch.cat([b,c.sigmoid()],-1)
        # 基线始终使用原始单次输出，避免批量 GEMM 尾数影响
        if n==0:
            torch.testing.assert_close(out[inv[0]],y[0],atol=.001,rtol=.001)
        out[inv[0]]=y[0]
        assert torch.isfinite(out).all()
        d=dict(gt=g,enc=torch.cat([r.sigmoid(),prob],-1)[0],level=l[0],ids=ids,out=out,map=inv,
               scores=torch.cat(values),u=u[3][0])
        atomic(dict(key=sig,**{k:v.cpu() for k,v in d.items()}),path)
        if n%200==0:print(n,total,clock()-start,flush=True)
    assert total==59872
    probe.close()
    bench(net,heads[3])
    print('validated',len(rows),total,clock()-start)
if __name__=='__main__':run()
