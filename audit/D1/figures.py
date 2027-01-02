"""论文图和真实图像案例。"""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
import cv2
from pathlib import Path

COLORS=['#00788a','#d85b30','#6c53a5','#8a9e31','#24496e']
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.right':False,
                     'axes.spines.top':False,'pdf.fonttype':42,'axes.prop_cycle':plt.cycler(color=COLORS)})

def finish(out,key):
    plt.tight_layout()
    for ext in ('pdf','png'):
        plt.savefig(out/f'{key}.{ext}',dpi=320,bbox_inches='tight')
    plt.close()

def bar(df,out,key,ylabel,rot=0):
    ax=df.plot.bar(figsize=(8,4.2),rot=rot,width=.8)
    ax.set_xlabel('')
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.16),ncol=5)
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.16)
    finish(out,key)

def plots(folder,out,comparison):
    def get(name):
        return pd.read_csv(folder/(name+'.csv'),keep_default_na=False,na_values=[''])
    def pivot(t,a,b,c):
        return t.pivot(index=a,columns=b,values=c)
    t=get('scale_coverage')
    groups=['Tiny','Small','Medium','Large','GE60','All']
    bar(pivot(t,'group','stage','iou50').loc[groups,['P3','P4','P5','All']]*100,out,'01_levels','GT coverage at IoU 0.50 (%)')
    ex=get('scale_exclusive_coverage').query('threshold == 0.5')
    bar(pivot(ex,'set','group','share')[['All','Tiny','GE60']]*100,out,'02_intersections','Share of GT (%)',28)
    hist=get('score_histogram')
    fig,axes=plt.subplots(1,3,figsize=(11,3.5),sharey=True,layout='constrained')
    for ax,(p,z) in zip(axes,hist.groupby('layer')):
        v=np.zeros((40,40))
        v[z.iou_bin,z.conf_bin]=z['count']
        im=ax.imshow(np.ma.masked_equal(v,0),origin='lower',extent=(0,1,0,1),norm=LogNorm(1,hist['count'].max()),cmap='viridis')
        ax.set(title='P'+str(p),xlabel='Confidence')
    axes[0].set_ylabel('Best IoU')
    fig.colorbar(im,ax=axes,label='Candidates',shrink=.75)
    for ext in ('pdf','png'):
        fig.savefig(out/('04_score_iou.'+ext),dpi=320,bbox_inches='tight')
    plt.close()
    bins=get('score_calibration')
    fig,axes=plt.subplots(1,2,figsize=(9,3.8))
    for ax,pool in zip(axes,['all','foreground']):
        for p,z in bins[(bins.axis=='conf')&(bins.pool==pool)].groupby('layer'):
            ax.step(z.hi,100*z.n.cumsum()/z.n.sum(),where='post',label=f'P{p}')
        ax.set(xscale='log',xlabel='Confidence (upper bin edge)',ylabel='Cumulative share (%)',title=pool.title())
        ax.legend(frameon=False)
    finish(out,'03_confidence')
    r=get('missed_gt_ranking')
    for text,z in [('All',r),('Tiny',r[r['size']=='Tiny']),('GE60',r[r.density!='Normal'])]:
        if len(z):plt.step(sorted(z['first']),np.arange(1,len(z)+1)/len(z),label=text)
    plt.axvline(900,ls='--',lw=1,color='grey')
    plt.xscale('log')
    plt.xlabel('First rank at IoU ≥ 0.50 among Top-300 misses')
    plt.ylabel('Cumulative fraction')
    plt.legend()
    finish(out,'05_rank')
    err=get('tiny_localization_error').query("subset=='All' and choice=='best' and sample=='miss'").set_index('group')
    z=err.reindex(['Tiny-1','Tiny-2','Tiny-3','Tiny-4','Tiny'])
    bar(z[['center_rescue','wh_rescue']].div(z.n,axis=0).mul(100).rename(columns={'center_rescue':'GT center','wh_rescue':'GT dimensions'}),out,'06_counterfactual','Recovered misses (%), GT-assisted')
    border=get('boundary_analysis')
    bar(pivot(border,'subset','group','all50').reindex(['Touch','Within2','Within4','Interior','Thin','Regular'])[['Tiny','All']]*100,out,'07_border','Initial coverage (%)')
    anchors=get('anchor_scale_analysis').query("stage=='grid'")
    bar(pivot(anchors,'scale','group','cov50').reindex(columns=['Tiny','Small','Medium','All'])*100,out,'08_anchor','Raw anchor coverage (%) by P3 side ratio')
    joint=get('size_density_analysis')
    heat=pivot(joint,'size','density','loss').reindex(index=groups[:4],columns=['Normal','Dense','Very Dense'])*100
    counts=pivot(joint,'size','density','gt').reindex_like(heat)
    fig,ax=plt.subplots(figsize=(6,4))
    from matplotlib.colors import PowerNorm
    im=ax.imshow(heat,cmap='YlOrRd',norm=PowerNorm(.4,vmin=0,vmax=100),aspect='auto')
    for (i,j),x in np.ndenumerate(heat.values):
        ax.text(j,i,'n=0' if np.isnan(x) else f'{x:.2f}\n(n={counts.iat[i,j]:,.0f})',
                ha='center',va='center',color='white' if x>30 else 'black')
    ax.set_xticks(range(3),heat.columns)
    ax.set_yticks(range(4),heat.index)
    fig.colorbar(im,ax=ax,ticks=[0,1,5,10,25,50,100],label='Top-300 loss (pp, power scale)')
    finish(out,'09_joint')
    q=get('query_allocation')
    q=q[q.stage.str.startswith('q_')].copy()
    q.stage=q.stage.str[2:]
    bar(pivot(q,'stage','group','iou50').loc[q.stage.unique(),['All','Tiny','GE60']]*100,out,'10_budget','Encoder GT coverage (%)',40)
    a=get('query_allocation_decoder').set_index('method')
    bar(a[['AP50','AP50_95','Tiny_AP50','GE60_R']]*100,out,'10_decoder','Detector metrics (%)')
    o=get('oracle_decoder').set_index('method')
    bar(o.loc[['O0','O1','O2','O3','O4'],['AP50','AP75','AP50_95','Tiny_AP50']]*100,out,'11_oracle','GT-assisted Oracle Analysis (%)')
    bar(comparison.set_index('model')[['P3','P4','P5']]*100,out,'12_comparison','Share of selected indices (%)')
    v=get('query_replacement').query("group=='All'").set_index('stage')
    for k,label in [('q_','Encoder'),('d_','Decoder')]:
        plt.plot([0,5,10,20,30,50],v.loc[[k+s for s in ('O0','R5','R10','R20','R30','R50')],'net'],'o-',label=label)
    plt.xlabel('Maximum replacements per image')
    plt.ylabel('Net additional covered GT')
    plt.title('GT-assisted Oracle Analysis')
    plt.legend()
    finish(out,'13_replacement')

def cases(folder,out,images):
    g=pd.read_csv(folder/'per_gt.csv')
    cases=[('Dense',g[(g['count']>=60)&(g.loss==1)&(g['first']<=900)]),
           ('Tiny',g[(g['size']=='Tiny')&(g.all50==0)&(g.edge>4)]),
           ('Edge',g[(g['size']=='Tiny')&(g.all50==0)&(g.edge==0)])]
    chosen=[]
    root=Path(__file__).resolve().parents[2]
    for tag,z in cases:
        if not len(z): continue
        row=z.iloc[0]
        img=cv2.imread(str(root/'datasets/PanNuke/images/val'/(row.image+'.jpg')))[:,:,::-1]
        with np.load(images/(row.image+'.npz')) as f:
            b=f['b']*256
            gt=f['gt'][:,1:]*256
            ids=f['q_Q0']
            new=f['q_NMS']
            y=f['d_Q0']
            filtered=y[y[:,4:].max(1)>.25,:4]*256
            hidden=np.flatnonzero((f['iou']>=.5)&(np.arange(len(b))>=300))
            levels=f['level']
            fig,axes=plt.subplots(2,4,figsize=(13,7))
            def rect(ax,boxes,color,lw=.8):
                for x,y0,w,h in boxes:
                    ax.add_patch(Rectangle((x-w/2,y0-h/2),w,h,fill=False,edgecolor=color,lw=lw))
            for ax,title in zip(axes.flat,['Original','GT','Top-300','Excluded (IoU ≥ 0.5)','P3 / P4 / P5','NMS + refill','Decoder (score > .25)','Target crop']):
                ax.imshow(img,extent=(0,256,256,0))
                ax.set(xlim=(0,256),ylim=(256,0),title=title)
                ax.axis('off')
            ax=axes.flat
            rect(ax[1],gt,'cyan')
            rect(ax[2],b[ids],'#ffd449',.4)
            rect(ax[3],b[hidden],'yellow',.5)
            for layer,color in zip([3,4,5],['cyan','#ffd449','#ef44c9']):
                rect(ax[4],b[ids[levels[ids]==layer]],color,.5)
            rect(ax[5],b[new],'#ffd449',.45)
            rect(ax[6],filtered,'cyan')
            for k in [1,3,7]:rect(ax[k],gt[[row.id]],'red',1.3)
            rect(ax[7],b[[int(row.best_rank)-1]],'yellow',1.2)
            ax[7].set(xlim=(max(0,row.x-22),min(256,row.x+22)),ylim=(min(256,row.y+22),max(0,row.y-22)))
            fig.suptitle(f'{tag}  /  {row.image}  /  GT {row.id}   •   P3 cyan, P4 gold, P5 pink   •   Crop: red GT, yellow best IoU')
            finish(out,tag)
            chosen.append(row)
    pd.DataFrame(chosen)[['image','id','size','density','edge','best_rank','best_iou']].to_csv(out/'examples.csv',index=False)
