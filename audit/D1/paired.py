"""在同一 GT、相近 IoU 条件下配对各层的最佳候选，减少类别与目标大小混杂。"""
import numpy as np
import pandas as pd
from itertools import combinations

def paired_tables(g,v,folder):
    layers=[]
    pairs=[]
    for key,mask in [('All',np.ones(len(g),bool)),('Tiny',g['size']=='Tiny'),('GE60',g.dense),('InteriorTiny',(g['size']=='Tiny')&(g.edge>4))]:
        for p in ['P3','P4','P5']:
            raw=v[p][mask]
            sel=v[p+'_selected'][mask]
            yes=v["q_Q0"][mask]
            for t,col in [(.5,1),(.75,2)]:
                hit=raw[:,col]>0
                layers.append(dict(group=key,layer=p,threshold=t,gt=len(raw),n=hit.sum(),
                    best_conf_median=np.median(raw[hit,6]),best_rank_median=np.median(raw[hit,8]),
                    low_score=((raw[:,6]<=.25)&hit).sum(),best_selected=((raw[:,8]<=300)&hit).sum(),
                    retained=(sel[:,col]>0).sum(),lost_by_all_scales=(hit&(yes[:,col]==0)).sum()))
        for l,r in combinations(['P3','P4','P5'],2):
            a,b=v[l][mask],v[r][mask]
            same=(a[:,1]>0)&(b[:,1]>0)&(abs(a[:,5]-b[:,5])<=.02)
            if same.any():
                x,y=a[same],b[same]
                pairs.append(dict(group=key,left=l,right=r,n=same.sum(),mean_left=x[:,6].mean(),
                    mean_right=y[:,6].mean(),score_gap=np.mean(x[:,6]-y[:,6]),iou_gap=np.mean(x[:,5]-y[:,5]),
                    left_higher=(x[:,6]>y[:,6]).mean(),left_top=(x[:,8]<=300).mean(),right_top=(y[:,8]<=300).mean()))
    pd.DataFrame(layers).to_csv(folder/'layer_quality.csv',index=False)
    pd.DataFrame(pairs).to_csv(folder/'paired_quality.csv',index=False)

def attribution(g,v,folder):
    """把初始误差、候选首次命中和最终是否保留放到同一 GT 记录上。"""
    rows=[]
    for name,mask in [('All',np.ones(len(g),bool)),('Tiny',g['size']=='Tiny'),
                      ('Small',g['size']=='Small'),('GE60',g.dense)]:
        for zone,inside in [('All',True),('Contact',g.touch),('Noncontact',~g.touch),
                            ('ContactThin',g.touch&g.thin),('ContactRegular',g.touch&~g.thin),
                            ('InteriorRegular',(g.edge>4)&~g.thin)]:
            z=g[mask&inside]
            if len(z)==0:continue
            miss=z[z.all50==0]
            lost=z[z.loss==1]
            rows.append(dict(group=name,zone=zone,n=len(z),images=z.image.nunique(),
                    initial_miss=len(miss),initial_miss_rate=len(miss)/len(z),rank_lost=len(lost),
                    rank_rate=len(lost)/len(z),top900_new=(lost['first']<=900).sum(),
                    after900=(lost['first']>900).sum(),correct_low=lost.correct_low.sum(),
                    fix_center=(miss.best_fix_center>=.5).sum(),fix_size=(miss.best_fix_wh>=.5).sum(),
                    rescued=lost.final50.sum(),filtered_class=z.class_filtered.mean()))
    pd.DataFrame(rows).to_csv(folder/'attribution.csv',index=False)
    # 对比只有来源层变化时，筛选新增和解码新增的同一性。
    rows=[]
    for name in [k[2:] for k in v.files if k.startswith('d_') and not k.endswith('_filtered')]:
        for tag,idx in [('All',g.index),('Tiny',g[g['size']=='Tiny'].index),('GE60',g[g.dense].index)]:
            for col,metric in [(1,'iou50'),(2,'iou75'),(3,'class50')]:
                a,b,c,d=(v[k][idx,col].astype(bool) for k in ['q_Q0','q_'+name,'d_Q0','d_'+name])
                rows.append(dict(group=tag,metric=metric,method=name,gt=len(idx),enc_lost=(a&~b).sum(),
                       enc_add=(~a&b).sum(),kept_add=(~a&b&d).sum(),unique_add=(~a&b&~c&d).sum(),
                       dec_add=(~c&d).sum(),dec_lost=(c&~d).sum(),dec_net=int(d.sum())-int(c.sum())))
    z=pd.DataFrame(rows)
    special=z.method.str.startswith(('O','R'))
    z[~special].to_csv(folder/'transfer.csv',index=False)
    if special.any():
        z[special].to_csv(folder/'oracle_transfer.csv',index=False)
