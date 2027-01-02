"""A1-P 归档与制图。无命中事件时明确标出，不补造案例。"""
from report import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'axes.prop_cycle':plt.cycler(color=['#127a86','#cd5630','#5744ae','#809a27','#a04c81'])})
def save(name,folder='figures'):
    plt.tight_layout()
    for ext in ['png','pdf']:
        plt.savefig(E/folder/f'{name}.{ext}',dpi=320,bbox_inches='tight')
    plt.close()
def archive():
    results=[]
    metrics=[]
    for k in range(1,6):
        root=folder(k)
        d=json.loads((root/'done.json').read_text())
        r=pd.read_csv(root/'results.csv')
        assert 1<=len(r)<=50 and np.isfinite(r.values).all()
        assert r.val_loss.argmin()+1==d['best']==load(root/'weights/best.pt')['epoch']
        metrics.append(dict(**r.iloc[d['best']-1].to_dict(),**d,params=load(root/'weights/best.pt')['cfg']['parameters']))
        results.append(r)
        shutil.copyfile(root/'args.yaml',E/'configs'/f'P{k}.yaml')
    pd.concat(results).to_csv(B/'utility_training.csv',index=False)
    pd.DataFrame(metrics).to_csv(B/'utility_prediction.csv',index=False)
    for key in ('train_loss','val_loss'):
        plt.subplot(1,2,1 if key=='train_loss' else 2)
        for r in results:
            plt.plot(r.epoch,r[key],label=f'P{r.variant.iloc[0]}')
        plt.title(key.replace('_',' ').title())
        plt.xlabel('Epoch')
        plt.ylabel('BCE')
        plt.legend(fontsize=8)
    plt.gcf().set_size_inches(9,3.6)
    save('02_loss')
    v=read('val',dev)
    with torch.no_grad():
        pred=trained(3)(*inputs(v)).sigmoid().flatten().cpu().numpy()
    d=pd.DataFrame(dict(scale=v['level'].flatten().cpu().numpy(),pred=pred,y=v['Y'][:,:,2].flatten().cpu().numpy()))
    d['ae']=abs(d.pred-d.y)
    d.groupby('scale').agg(n=('y','size'),MAE=('ae','mean'),prediction=('pred','mean'),truth=('y','mean')).to_csv(B/'utility_by_scale.csv')
    d['bin']=pd.qcut(d.pred,20,duplicates='drop')
    z=d.groupby('bin',observed=True)[['y','pred']].mean()
    z.to_csv(B/'calibration.csv')
    plt.plot(z.pred,z.y,'o-',label='Equal-count bins')
    plt.plot([0,z.pred.max()],[0,z.pred.max()],'--',color='grey',label='Identity')
    plt.xlabel('Mean predicted utility')
    plt.ylabel('Mean observed Y3')
    plt.legend()
    save('03_utility')
    for k,z in d.groupby('scale'):
        plt.ecdf(z.pred,label=f'P{k}') if hasattr(plt,'ecdf') else plt.plot(np.sort(z.pred),np.arange(1,len(z)+1)/len(z),label=f'P{k}')
    plt.xscale('log')
    plt.xlabel('Predicted utility')
    plt.ylabel('Cumulative share')
    plt.legend()
    save('04_scale')
    fig,ax=plt.subplots(figsize=(11,2.2))
    ax.axis('off')
    for i,txt in enumerate(['Top 900\nF, box, P, level','273 → 64 → 32\nLN / SiLU','Utility\nsigmoid','Score fusion\nprotect 280','≤ 5 swaps\n300 queries','Frozen decoder\n300 × 9']):
        x=(i+.5)/6
        ax.text(x,.5,txt,ha='center',va='center',bbox=dict(boxstyle='round,pad=.65',facecolor='#e4f6f4',edgecolor='#127a86'))
        if i:ax.annotate('',(x-.067,.5),(x-.099,.5),arrowprops=dict(arrowstyle='->'))
    save('01_head')
def plots():
    df=pd.read_csv(B/'model_comparison.csv').set_index('method')
    assert np.isfinite(df.values).all() and len(df)==len(names)
    assert np.allclose(df.loc['P0'],df.loc['r0'])
    d1=pd.read_csv(E.parent/'D1_Query_Diagnosis/tables/query_allocation_decoder.csv').iloc[0]
    cols=['precision','recall','AP50','AP75','AP50_95','Tiny_AP50']
    rep=pd.DataFrame({'D1_CPU':d1[cols].astype(float),'A1_P0':df.loc['P0',cols]})
    rep['delta_pp']=100*(rep.A1_P0-rep.D1_CPU)
    assert rep.delta_pp.abs().max()<.5
    rep.to_csv(B/'baseline_reproduction.csv')
    for title,cols,ids in [('05_detection',cols[:5],['P0','P3']),('06_tiny',['Tiny_AP50','Tiny_R50','Small_AP50'],names[:6]),
                           ('07_sources',['P3','P4','P5'],names),('10_targets',['AP50_95','Tiny_AP50'],['P0','P3','P4','P5'])]:
        (df.loc[ids,cols]*100).plot.bar(rot=25,figsize=(8,4))
        plt.ylabel('Selected share (%)' if title.startswith('07') else 'Metric (%)')
        plt.legend(loc='lower center',ncol=3)
        save(title)
    for title,ids,xx,label in [('08_limit',['r0','P3','r10','r20'],[0,5,10,20],'Replacement limit'),
                              ('09_alpha',['a25','P3','a75','a100'],[.25,.5,.75,1],'Fusion weight')]:
        for c in ['AP50_95','Tiny_AP50']:
            plt.plot(xx,100*(df.loc[ids,c]-df.loc['P0',c]),'o-',label=c)
        plt.xlabel(label)
        plt.ylabel('Change from P0 (pp)')
        plt.legend()
        save(title)
    ef=pd.read_csv(B/'efficiency.csv').set_index('method')
    lat=pd.read_csv(B/'latency.csv')
    for k in ef.index:
        ef.loc[k,'ms']=lat[k].median()
        plt.scatter(ef.loc[k,'ms'],df.loc[k,'AP50_95']*100,label=k)
    plt.ticklabel_format(useOffset=False)
    plt.xlabel('Latency (ms / image)')
    plt.ylabel('AP50–95 (%)')
    plt.legend()
    save('13_speed')
    for event in ['gain','lost']:
        tab=pd.read_csv(B/'examples.csv')
        hits=tab[(tab.event==event)&(tab.stage=='dec')]
        if hits.empty:hits=tab[tab.event==event]
        if hits.empty:continue
        row=hits.sort_values('method',key=lambda s:s!='P3').iloc[0]
        im=cv2.imread(str(D/'images/val'/(row.image+'.jpg')))[:,:,::-1]
        data=load(A/'raw_results'/(row.image+'.pt'))
        truth=data['gt'][[row.id],1:].numpy()
        fig,axes=plt.subplots(1,3,figsize=(9,3.5))
        for k,ax in zip(['GT','P0',row.method],axes):
            ax.imshow(im,extent=(0,256,256,0))
            ax.axis('off')
            title=k
            xx,yy=truth[0,:2]*256
            ax.set(xlim=(max(0,xx-40),min(256,xx+40)),ylim=(min(256,yy+40),max(0,yy-40)))
            draw=[(truth,'cyan')]
            if k!='GT':
                j=names.index(k)
                pred=(data['out'][data['map'][j]] if row.stage=='dec' else data['enc'][data['ids'][j]])[:,:4].numpy()
                v=iou(truth,pred)[0]
                title+=f'  IoU {v.max():.3f}'
                draw.append((pred[[v.argmax()]],'#ffbd33'))
            for q,color in draw:
                x,y,w,h=q[0]*256
                ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,fill=False,ec=color,lw=1.8))
            ax.set_title(title)
        fig.suptitle(f'{row.image}  GT {row.id}   {row.stage} coverage: {event}   /   GT cyan, best box gold')
        save('11_gain' if event=='gain' else '12_loss','visualization')
if __name__=='__main__':
    if 'plots' not in sys.argv:archive()
    if 'archive' not in sys.argv:plots()
