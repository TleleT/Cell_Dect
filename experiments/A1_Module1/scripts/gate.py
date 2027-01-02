"""核实融合分差和实际替换机会，仅读取既有输出。"""
from evaluate_sduqs import *
def gate():
    rows=[]
    for p in sorted((A/'raw_results').glob('*.pt')):
        d=load(p)
        s=d['scores'][0]
        v=d['scores'][names.index('P3')]
        u=d['u']
        assert torch.equal(v,(s+u)*.5)
        assert torch.equal(d['ids'][names.index('P3')],select(s[None],u[None])[0][0])
        for i,t in enumerate([s,u,v]):
            rows.append([p.stem,['S','U','V'][i],float(t[280:300].min()),float(t[300:].max()),
                         float(t[300:].max()-t[280:300].min())])
    df=pd.DataFrame(rows,columns=['image','signal','min_old','max_new','gap'])
    assert len(df)==2523*3
    df.to_csv(A/'gate.csv',index=False)
    res=[]
    for name,z in df.groupby('signal'):
        res.append([name,z.min_old.mean(),z.max_new.mean(),*z.gap.quantile([.5,.95,.99,1]),(z.gap>0).sum(),(z.gap>.02).sum()])
    pd.DataFrame(res,columns='signal min_old max_new median p95 p99 max above0 above002'.split()).to_csv(E/'tables/gate.csv',index=False)
if __name__=='__main__':gate()
