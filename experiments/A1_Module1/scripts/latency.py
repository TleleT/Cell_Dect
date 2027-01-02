"""交替运行两条在线路径，单独测量端到端时间，排除阶段内部同步。"""
from evaluate_sduqs import *
import evaluate_sduqs as ev
@torch.inference_mode()
def main():
    net=model()
    head=trained(3)
    h=net.model[-1]
    rows=[]
    for j,p in enumerate(paths('val')[:120]):
        im=cv2.imread(str(p))
        x=torch.from_numpy(cv2.resize(im,(640,640))[:,:,::-1].copy()).permute(2,0,1)[None].to(dev).float()/255
        times={}
        for k in ([0,3] if j%2==0 else [3,0]):
            method=route(h,head,[]) if k else h._get_decoder_input
            with patch.object(h,'_get_decoder_input',method),patch.object(ev,'clock',time.perf_counter):
                torch.cuda.reset_peak_memory_stats()
                start=clock()
                pred=net(x)[0]
                ms=1000*(clock()-start)
                assert pred.shape==(1,300,9) and pred.isfinite().all()
                times[k]=(ms,torch.cuda.max_memory_allocated())
        if j>=20:rows.append([p.stem,*times[0],*times[3]])
    df=pd.DataFrame(rows,columns='image P0 peak0 P3 peak3'.split())
    df['delta']=df.P3-df.P0
    df.to_csv(E/'tables/latency.csv',index=False)
    print(df.median(numeric_only=True))
if __name__=='__main__':main()
