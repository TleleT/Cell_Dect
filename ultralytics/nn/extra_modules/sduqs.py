"""独立效用头。只处理候选，不依赖 GT 或训练缓存。"""
import torch
from torch import nn

class ScaleConditionedDecoderUtilityHead(nn.Module):
    def __init__(self,dim=256,nc=5,levels=3,emb=8,width=(64,32)):
        super().__init__()
        self.dim=dim
        self.level=nn.Embedding(levels,emb) if emb else None
        a,b=width
        self.net=nn.Sequential(nn.Linear(dim+4+nc+emb,a),nn.LayerNorm(a),nn.SiLU(),
                               nn.Linear(a,b),nn.SiLU(),nn.Linear(b,1))

    def forward(self,f,b,p,l):
        xs=[f[...,:self.dim],b,p]
        if self.level is not None:
            xs.append(self.level(l.long()-3))
        return self.net(torch.cat(xs,-1))

def select(s,u,alpha=.5,limit=5,margin=.02,protect=280,q=300,full=False):
    """原生顺序优先，同分时按原始排名，返回池内索引。"""
    v=(1-alpha)*s+alpha*u
    ids=torch.arange(q,device=s.device).expand(len(s),-1).clone()
    if not alpha or not limit:
        return ids,v
    if full:
        return v.argsort(dim=1,descending=True,stable=True)[:,:q],v
    old=v[:,protect:q].argsort(dim=1,stable=True)[:,:limit]+protect
    new=v[:,q:].argsort(dim=1,descending=True,stable=True)[:,:old.size(1)]+q
    change=v.gather(1,new)>v.gather(1,old)+margin
    ids.scatter_(1,old,torch.where(change,new,old))
    return ids,v
