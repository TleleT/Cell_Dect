"""跨模型核查、论文表格与图表。只复制轻量文件。"""
from pathlib import Path
import json,shutil,hashlib,sys
import pandas as pd
import numpy as np
from figures import cases,plots

ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'runs/audit/D1'
E=ROOT/'experiments/D1_Query_Diagnosis'
T=E/'tables'

def extra(folder,tag):
    root=folder.parent
    g=pd.read_csv(folder/'per_gt.csv')
    assert len(g)==59872 and not g.duplicated(['image','id']).any()
    g['border_type']=np.select([g.edge==0,g.edge<=2,g.edge<=4],['Touch','1-2','3-4'],default='Interior')
    g['size4']=np.where(g['size']=='Tiny',g['sub'],g['size'])
    g['uncovered']=g.all50==0
    g['dense']=g['count']>=60
    g['rescued']=(g.loss==1)&(g.final50==1)
    g.groupby(['size4','border_type','thin']).agg(gt=('id','size'),miss=('uncovered','sum'),
        top_loss=('loss','sum'),final=('final50','mean'),filtered=('class_filtered','mean')).to_csv(folder/'edge_detail.csv')
    g.groupby(['size','category','dense','touch']).agg(gt=('id','size'),all50=('all50','mean'),
        loss=('loss','mean'),final=('final50','mean'),filtered=('class_filtered','mean')).to_csv(folder/'strata.csv')
    m=pd.read_csv(folder/'missed_gt_ranking.csv')
    m['correct_any']=m.correct>0
    m.groupby(['best_level','band']).agg(gt=('id','size'),correct_low=('correct_low','sum'),
        any_correct=('correct_any','sum'),tiny=('size',lambda s:(s=='Tiny').sum()),
        score=('best_score','median'),best_rank=('best_rank','median'),iou=('best_iou','median')).to_csv(folder/'missed_summary.csv')
    old=ROOT/'runs/audit'/('pannuke_rtdetr_r18_b0'+('_continuous' if tag=='continuous' else ''))
    baseline=pd.read_csv(old/'gt_coverage.csv')
    assert ((g.image+'.jpg').values==baseline.image.values).all() and (g.id.values==baseline.gt_id.values).all()
    v=np.load(folder/'gt_by_stage.npz')
    comparison=[]
    from paired import paired_tables,attribution
    paired_tables(g,v,folder)
    attribution(g,v,folder)
    for method,key in [('All','all'),('q_Q0','native'),('d_Q0','final'),('d_Q0_filtered','filtered')]:
        for i,metric in enumerate(['iou30','iou50','iou75','class50','center12']):
            a=v[method][:,i]
            b=baseline[key+'_'+metric].values
            comparison.append(dict(model=tag,stage=key,metric=metric,D1=int(a.sum()),B0=int(b.sum()),
                                   disagree=int((a!=b).sum()),delta_pp=100*(a-b).mean()))
    assert sum(r['disagree'] for r in comparison)==len(pd.read_csv(root/'backend_differences.csv'))
    pd.DataFrame(comparison).to_csv(folder/'reproduction.csv',index=False)
    summary=pd.read_csv(folder/'scale_coverage.csv')
    exclusive=pd.read_csv(folder/'scale_exclusive_coverage.csv')
    for col in ['count','selected_count']:
        assert (exclusive.groupby(['threshold','group'])[col].sum()==exclusive.groupby(['threshold','group']).gt.first()).all()
    allocation=pd.read_csv(folder/'selected_budget.csv')
    assert (allocation[['P3','P4','P5']].sum(axis=1)==2523*300).all()
    dist=allocation.set_index('method').loc['Q0']
    ap=pd.read_csv(folder/'query_allocation_decoder.csv').set_index('method').loc['Q0']
    assert np.isfinite(ap.values.astype(float)).all()
    data=dict(model=tag,**{p:dist[p]/(2523*300) for p in ['P3','P4','P5']},
              all50=g.all50.mean(),top50=g.top50.mean(),final50=g.final50.mean(),
              class_filtered=g.class_filtered.mean(),lost=int(g.loss.sum()),initial=int(g.uncovered.sum()),
              top_recovered=int(g.rescued.sum()),AP50=ap.AP50,AP=ap.AP50_95)
    for name,key in [('P3','P3'),('P4','P4'),('P5','P5')]:
        row=summary[(summary.stage==key)&(summary.group=='All')].iloc[0]
        data[name+'_fg_rate']=row.fg/row.candidates
        data[name+'_selection_rate']=dist[name]/row.candidates
    # 候选 GT 覆盖集合的一致性，与双模型最终精度分开。
    vectors={k:v[k][:,1].astype(bool) for k in ['P3','P4','P5','All','q_Q0','d_Q0','d_Q0_filtered']}
    return data,vectors,g

def main():
    summary=[]
    for p in [T,D/"comparison",E/"figures",E/"configs",E/"visualization"]:
        p.mkdir(exist_ok=True,parents=True)
    sets=[]
    perf=[]
    for tag in ['continuous','previous']:
        folder=D/tag/'tables'
        data,vec,g=extra(folder,tag)
        summary.append(data)
        sets.append(vec)
        dest=T if tag=='continuous' else T/tag
        dest.mkdir(exist_ok=True,parents=True)
        for src in folder.glob('*.csv'):
            if src.stem in ('per_gt','per_image_selection'): continue
            if src.stem in ['oracle_transfer','oracle_analysis','oracle_decoder','oracle_budget','query_replacement']:
                target=dest/'GT_assisted_Oracle'
            else:
                target=dest
            target.mkdir(exist_ok=True)
            if src.stem=='paired_decoder':
                pairs=pd.read_csv(src)
                mask=pairs.method.str.startswith(('O','R'))
                pairs[~mask].to_csv(target/src.name,index=False)
                if mask.any():
                    oracle=dest/'GT_assisted_Oracle'
                    oracle.mkdir(exist_ok=True)
                    pairs[mask].to_csv(oracle/src.name,index=False)
            else:
                assert src.stat().st_size<1500000
                shutil.copyfile(src,target/src.name)
        parts=[json.loads(f.read_text()) for f in (D/tag/'images').glob('part*.json')]
        assert sum(v['images'] for v in parts)==2523
        config=dict(model=tag,parts=parts,steps={f.stem:json.loads(f.read_text()) for f in folder.glob('*.json')})
        (E/'configs'/(tag+'.json')).write_text(json.dumps(config,indent=2))
        for key,value in config['steps'].items():
            perf.append(dict(model=tag,stage=key,**value))
    comp=pd.DataFrame(summary)
    comp.to_csv(T/'baseline_comparison.csv',index=False)
    pd.DataFrame(perf).to_csv(T/'runtime.csv',index=False)
    overlap=[]
    for group,mask in [('All',np.ones(len(g),bool)),('Tiny',g['size']=='Tiny'),('GE60',g.dense)]:
        for k in sets[0]:
            x,y=(z[k][mask] for z in sets)
            overlap.append(dict(group=group,stage=k,both=(x&y).sum(),continuous_only=(x&~y).sum(),
                                previous_only=(y&~x).sum(),neither=(~x&~y).sum(),jaccard=(x&y).sum()/(x|y).sum()))
    pd.DataFrame(overlap).to_csv(T/'cross_model_overlap.csv',index=False)
    for k in ['baseline_comparison','cross_model_overlap']:
        shutil.copyfile(T/(k+'.csv'),D/'comparison'/(k+'.csv'))
    plots(D/'continuous/tables',E/'figures',comp)
    cases(D/'continuous/tables',E/'visualization',D/'continuous/images')
    print(comp.to_string(),flush=True)

if __name__=='__main__':
    main()
