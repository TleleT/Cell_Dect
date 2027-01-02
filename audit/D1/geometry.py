"""像素坐标下的反事实误差与参考框几何上限。"""
import numpy as np

def paired(a,b):
    z=np.maximum(0,np.minimum(a[:,:2]+a[:,2:]/2,b[:,:2]+b[:,2:]/2)-
                 np.maximum(a[:,:2]-a[:,2:]/2,b[:,:2]-b[:,2:]/2)).prod(1)
    return z/(a[:,2:].prod(1)+b[:,2:].prod(1)-z)

def errors(gt,p):
    d=p-gt
    dx,dy,dw,dh=d.T
    rw,rh=(p[:,2:]/gt[:,2:]).T
    dist=np.hypot(dx,dy)
    return dict(iou=paired(gt,p),center=dist,norm_center=dist/np.sqrt(gt[:,2:].prod(1)),
                dx=dx,dy=dy,dw=abs(dw),dh=abs(dh),w_ratio_err=abs(rw-1),h_ratio_err=abs(rh-1),
                area_ratio_err=abs(rw*rh-1),aspect_err=abs(rw/rh-1),
                fix_center=paired(gt,np.c_[gt[:,:2],p[:,2:]]),
                fix_wh=paired(gt,np.c_[p[:,:2],gt[:,2:]]))

def anchor(gt,layer,grid=.05,mask=True):
    # 同层所有框尺寸相等。坐标分别最近的有效中心同时最大化相交宽、高。
    n=80//(2**(layer-3))
    lo=1 if mask and n==80 else 0
    center=(np.clip(np.floor(gt[:,:2]*n/256),lo,n-1-lo)+.5)*256/n
    side=grid*2**(layer-3)*256
    return np.c_[center,np.full_like(center,side)]

def geometry(gt):
    out={}
    for grid in (.025,.03,.04,.05,.06):
        vals=[]
        for l in (3,4,5):
            a=anchor(gt,l,grid)
            v=paired(gt,a)
            vals.append(v)
            if grid==.05:
                out['P'+str(l)]=errors(gt,a)
                out['P'+str(l)]['area_ratio']=a[:,2:].prod(1)/gt[:,2:].prod(1)
        out[str(grid)]=np.max(vals,axis=0)
    out['unmasked3']=paired(gt,anchor(gt,3,mask=False))
    out['unmasked']=np.maximum(out['unmasked3'],out['0.05'])
    return out
