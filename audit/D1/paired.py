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
