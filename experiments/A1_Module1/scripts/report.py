"""离线评价。仅按相同图、相同索引序列复用检测统计。"""
from evaluate_sduqs import *
from evaluation import Validator,detection,compute_ap
from ap_interval import resample
from pannuke import iou,NAMES,boxes
import multiprocessing as mp
B=E/'tables'
validator=Validator()
def small(g,y):
    # 复用项目排序，采用 D1 面积忽略规则，区间改为 [256,1024)
    p=validator.postprocess((torch.tensor(y[None]),))[0].numpy()
    c=p[:,5]
    b=p[:,:4]/640
    wh=b[:,2:]-b[:,:2]
    def eligible(a):return (a>=256)&(a<1024)
    keep=eligible(wh.prod(1)*65536)
    target=eligible(g[:,3]*g[:,4]*65536)
    m=iou(g[:,1:],np.c_[b[:,:2]+wh/2,wh])
    ok=(m>=.5)&(g[:,0,None]==c)
    flags=np.where(keep,0,-1).astype('i1')
    used=np.zeros(len(g),bool)
    for j in np.flatnonzero(ok.any(0)):
        ix=np.flatnonzero(ok[:,j]&~used)
        if ix.size:
            a=ix[(m[ix,j]+target[ix]).argmax()]
            flags[j]=int(target[a]) if target[a] else -1
            used[a]=True
    return flags
def coverage(g,y):
    m=iou(g[:,1:],y[:,:4])
    good=m>=.5
    fg=good.any(0)
    unique=len(np.unique(m[:,fg].argmax(0))) if fg.any() else 0
    return np.stack([good.any(1),(m>=.75).any(1),(good&(g[:,0,None]==y[:,4:].argmax(1))).any(1)],1),[fg.sum(),unique]
def one(p):
    d={k:v.numpy() for k,v in load(p).items() if k!='key'}
    g=d['gt']
    packed={}
    rows=[]
    for j,idx in enumerate(d['ids']):
        key=d['map'][j]
        if key not in packed:
            y=d['out'][key]
            enc=d['enc'][idx]
            a,counts=coverage(g,enc)
            b,_=coverage(g,y)
            packed[key]=(validator.scoring(g,y),small(g,y),a,b,counts)
        lv=d['level'][idx]
        v=d['scores'][j]
        rows.append([*[(lv==k).sum() for k in (3,4,5)],(idx>=300).sum(),v[:280].mean(),v[280:300].mean(),v[300:].mean(),v[300:].max(),d['u'][300:].max()])
    return g,packed,d['map'],np.array(rows)
def area_ap(truth,stats,flags):
    g=np.concatenate(truth)
    c=np.concatenate([s[2] for s in stats])
    score=np.concatenate([s[1] for s in stats])
    f=np.concatenate(flags)
    a=g[:,3]*g[:,4]*65536
    ap=[]
    for k,n in zip(*np.unique(g[(a>=256)&(a<1024),0],return_counts=True)):
        ix=np.flatnonzero((c==k)&(f>=0))
        tp=f[ix[np.argsort(-score[ix],kind='stable')]].cumsum()
        ap.append(compute_ap(tp/n,tp/np.arange(1,len(tp)+1))[0] if len(tp) else 0.)
    return np.mean(ap)
def bootstrap(truth,x,y):
    n=len(truth)
    if all(a is b for a,b in zip(x,y)):
        diff=np.zeros((301,3))
    else:
        w=np.vstack([np.ones(n,int),np.random.default_rng(3407).multinomial(n,np.ones(n)/n,size=300)])
        def calc(z):
            v=resample(truth,z,w)
            return np.c_[v[:,0],v.mean(1),resample(truth,z,w,True)]
        diff=calc(y)-calc(x)
    rows=[[name,d[0],*np.quantile(d[1:],[.025,.975])] for name,d in zip(['AP50','AP50_95','Tiny_AP50'],diff.T)]
    pd.DataFrame(rows,columns=['metric','P3_minus_P0','low','high']).to_csv(B/'bootstrap.csv',index=False)
def report():
    files=sorted((A/'raw_results').glob('*.pt'))
    assert len(files)==2523
    torch.set_num_threads(1)
    with mp.get_context('fork').Pool(6) as pool:
        data=list(pool.imap(one,files,chunksize=8))
    truth=[x[0] for x in data]
    g=np.concatenate(truth)
    assert len(g)==59872
    tiny=g[:,3]*g[:,4]*65536<256
    xy=boxes(g[:,1:])*256
    touch=np.round(np.minimum(xy[:,:2],256-xy[:,2:])).min(1)<=0
    records=[]
    examples=[]
    dist=[]
    for j,name in enumerate(names):
        sub=[x[1][x[2][j]] for x in data]
        stats,sm,en,de,cnt=map(list,zip(*sub))
        if j==0:ref=stats
        if name=='P3':main=stats
        a,b=np.concatenate(en),np.concatenate(de)
        if j==0:base=(a,b)
        r=dict(method=name)
        if j and all(x is y for x,y in zip(ref,stats)):
            r.update(metrics)
        else:
            metrics=detection(truth,stats)
            metrics['Small_AP50']=area_ap(truth,stats,sm)
            r.update(metrics)
        fg,uniq=np.sum(cnt,axis=0)
        z=np.stack([x[3][j] for x in data])
        r.update(Tiny_touch=b[tiny&touch,0].mean(),Tiny_internal=b[tiny&~touch,0].mean(),
                 foreground=fg,unique=uniq,duplicate=1-uniq/fg,swaps=z[:,3].mean(),changed=(z[:,3]>0).sum())
        for key,y,v in zip(['enc','dec'],[a,b],base):
            for col,m in enumerate(['50','75','class50']):r[key+m]=y[:,col].mean()
            for k,h in [('lost',v[:,0]&~y[:,0]),('gain',~v[:,0]&y[:,0])]:
                r[key+'_'+k]=h.sum()
                r[key+'_tiny_'+k]=(h&tiny).sum()
                if h.any():
                    ix=np.flatnonzero(h)[0]
                    ends=np.cumsum(list(map(len,truth)))
                    fi=np.searchsorted(ends,ix,side='right')
                    examples.append([name,key,k,files[fi].stem,ix-(ends[fi]-len(truth[fi]))])
        for k in range(3):r[f'P{k+3}']=z[:,k].mean()/300
        dist.append([name,*z[:,4:].mean(0),*np.quantile(z[:,3],[.5,.95,1])])
        records.append(r)
        print(name,r['AP50_95'],r['swaps'],flush=True)
    df=pd.DataFrame(records)
    df.to_csv(B/'model_comparison.csv',index=False)
    for key,seq in dict(alpha=['a25','P3','a75','a100'],replacement=['r0','P3','r10','r20'],margin=['m0','P3','m05'],ablation=names[:6]).items():
        df.set_index('method').loc[seq].to_csv(B/(key+('_results' if key=='ablation' else '_sensitivity')+'.csv'))
    pd.DataFrame(dist,columns='method protected tail reserve reserve_max utility_max swaps50 swaps95 max'.split()).to_csv(B/'query_distribution.csv',index=False)
    pd.DataFrame(examples,columns='method stage event image id'.split()).to_csv(B/'examples.csv',index=False)
    bootstrap(truth,ref,main)
if __name__=='__main__':
    report()
