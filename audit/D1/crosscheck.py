"""在相同设备上运行原始 B0 Probe，区分计算后端与重放差异。"""
import sys
import numpy as np
from run_d1 import ROOT,imports,torch,read_pair,check,pd,F
from b0 import Probe,measure

torch.set_num_threads(2)
model=sys.argv[1]
tag='pannuke_rtdetr_r18_b0'+('_continuous' if model=='continuous' else '')
base=ROOT/'runs/audit'/tag
ref=pd.read_csv(base/'gt_coverage.csv').groupby('image')
net=imports().RTDETR(str(ROOT/'runs/train'/tag/'weights/best.pt')).model.float().eval()
probe=Probe(net)
folder=ROOT/'runs/audit/D1'/model
rows=[]
for f in sorted((folder/'images').glob('*.npz')):
    with np.load(f) as z:
        if not z['diff']: continue
        name=f.stem+'.jpg'
        root=ROOT/'datasets/PanNuke'
        img,gt=read_pair(root/'images/val'/name,root/'labels/val'/(f.stem+'.txt'))
        stages,_,_=probe(img)
        expected=ref.get_group(name).copy()
        for k in ['all','native','final','filtered']:
            cols=[k+'_'+s for s in F]
            old=expected[cols].values
            val=measure(gt,stages[k])[0]
            for i,j in zip(*np.where(old!=val)):
                rows.append(dict(image=name,id=i,stage=k,metric=F[j],B0_GPU=old[i,j],B0_CPU=int(val[i,j])))
            expected[cols]=val.astype(int)
        diff=check(z,expected)
        if diff:
            raise RuntimeError((name,diff))
        print(name,'same-device B0 reproduced',len(rows),flush=True)
pd.DataFrame(rows).to_csv(folder/'backend_differences.csv',index=False)
