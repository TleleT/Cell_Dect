"""B0 验证集逐 GT 诊断。每图仅执行一次模型前向。"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.distance import cdist
from pannuke import ROOT, NAMES, iou, read_pair, save, table

sys.path.insert(0, str(ROOT))
KS = [50, 100, 200, 300, 400, 500, 600, 900]
TOP = [f'top{k}' for k in KS]
STAGES = ['all', *TOP, 'native', 'D1', 'D2', 'D3', 'final', 'filtered']
FLAGS = ['iou30', 'iou50', 'iou75', 'class50', 'center12']
DENS = ['Empty', 'Normal', 'Dense', 'Very Dense', 'GE60']
SIZE = ['Tiny', 'Small', 'Medium', 'Large']
GROUPS = dict(overall=['All'], density=DENS, size=SIZE, **{'class': NAMES})
PAIRS = [('all','top300'), ('top300','native'), ('native','D1'), ('D1','D2'),
         ('D2','D3'), ('native','final'), ('final','filtered')]
CONF = .25


class Probe:
    def __init__(self, model):
        self.model = model
        h = self.h = model.model[-1]
        self.layers = {}
        self.hooks = [h.register_forward_pre_hook(self.shapes),
                      h.enc_score_head.register_forward_hook(self.capture)]
        for i, layer in enumerate(h.decoder.layers):
            self.hooks.append(layer.register_forward_hook(
                lambda m, a, out, i=i: self.layers.__setitem__(i, (a[1], out))))

    def shapes(self, module, args):
        self.hw = [tuple(x.shape[-2:]) for x in args[0]]

    def capture(self, module, args, out):
        self.features, self.logits = args[0], out

    @torch.inference_mode()
    def __call__(self, image):
        from ultralytics.nn.modules.utils import inverse_sigmoid
        h = self.h
        self.layers.clear()
        x = torch.from_numpy(cv2.resize(image, (640,640))[:,:,::-1].copy()).permute(2,0,1)[None]
        final, raw = self.model(x.to(next(self.model.parameters()).device).float()/255)
        anchors, valid = h._generate_anchors(self.hw, dtype=self.features.dtype, device=self.features.device)
        boxes = (h.enc_bbox_head(self.features)+anchors).sigmoid()[0]
        score = self.logits.max(-1).values
        idx = torch.topk(score, 300, dim=1).indices[0]
        torch.testing.assert_close(self.logits[0,idx], raw[3][0])
        torch.testing.assert_close(boxes[idx], raw[2][0], atol=1e-5, rtol=1e-4)
        order = np.argsort(-score[0].cpu().numpy(), kind='stable')
        mask = valid.flatten().cpu().numpy()
        order = order[mask[order]]
        levels = np.repeat([3,4,5], [a*b for a,b in self.hw])
        origin = levels[idx.cpu().numpy()]

        def pack(b,s,level):
            if not torch.isfinite(b).all() or not torch.isfinite(s).all():
                raise ValueError('预测出现非有限值')
            return np.column_stack((b.cpu().numpy(), s.argmax(-1).cpu().numpy(), level))

        all_valid = pack(boxes,self.logits[0],levels)[order]
        stages = {'all': all_valid, **{name:all_valid[:k] for name,k in zip(TOP,KS)}}
        stages['native'] = pack(raw[2][0],raw[3][0],origin)
        for i in range(3):
            ref, out = self.layers[i]
            b = (h.dec_bbox_head[i](out)+inverse_sigmoid(ref)).sigmoid()
            s = h.dec_score_head[i](out)
            stages[f'D{i+1}'] = pack(b[0],s[0],origin)
        torch.testing.assert_close(torch.cat((b,s.sigmoid()),-1),final)
        stages['final'] = pack(final[0,:,:4], final[0,:,4:],origin)
        stages['filtered'] = stages['final'][final[0,:,4:].amax(-1).cpu().numpy() > CONF]
        return stages, int((~mask[idx.cpu().numpy()]).sum()), len(set(order[:300]) & set(idx.cpu().tolist()))


def measure(gt, pred):
    overlap = iou(gt[:,1:],pred[:,:4])
    hit = overlap >= .5
    same = gt[:,0,None] == pred[:,4]
    near = cdist(gt[:,1:3],pred[:,:2])*256 <= 12
    flags = np.column_stack([x.any(1) for x in (overlap>=.3,hit,overlap>=.75,hit & same,near)])
    fg = hit.any(0)
    unique = len(np.unique(overlap[:,fg].argmax(0))) if fg.any() else 0
    return flags, [len(pred),int(fg.sum()),unique,*[int(np.count_nonzero(pred[:,5]==i)) for i in (3,4,5)]]


def ratio(a,b):
    return float(a/b) if b else None


def metrics(counts, stats=None):
    n,*hits = map(int,counts)
    row = dict(gt=n,covered=hits[1],missed=n-hits[1],**{k:ratio(v,n) for k,v in zip(FLAGS,hits)})
    if stats is not None:
        q,fg,u,*levels = map(int,stats)
        row.update(queries=q,foreground=fg,unique_assigned=u,duplicates=fg-u,
                   duplicate_ratio=ratio(fg-u,fg),utilization=ratio(u,q))
        for i,l in enumerate(levels,3):
            row[f'P{i}'],row[f'P{i}_ratio'] = l,ratio(l,q)
        if sum(levels)!=q or not 0<=u<=fg<=q:
            raise ValueError(row)
    return row


def compare(flags):
    for a,b in PAIRS:
        yield a,b,flags[a][:,1],flags[b][:,1]
    for a in STAGES:
        yield a,a+'_class',flags[a][:,1],flags[a][:,3]
    yield 'final_class','filtered_class',flags['final'][:,3],flags['filtered'][:,3]


def analyze(model, paths, out):
    probe = Probe(model)
    per, examples = [], {}
    totals, transitions, stats = {}, {}, {}
    ngt = 0
    with (out/'gt_coverage.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image','gt_id','density','size','class','area','x','y','w','h']+
                        [s+'_'+f for s in STAGES for f in FLAGS])
        for j,path in enumerate(paths,1):
            img,gt = read_pair(path, path.parents[2]/'labels/val'/(path.stem+'.txt'))
            n = len(gt)
            ngt += n
            density = DENS[np.searchsorted([1,60,100],n,side='right')]
            area = gt[:,3]*gt[:,4]*256**2
            size = np.searchsorted([256,1024,4096],area,side='right')
            stages,invalid,common = probe(img)
            flags = {}
            for s,pred in stages.items():
                f,st = measure(gt,pred)
                flags[s] = f
                per.append(dict(image=path.name,density=density,stage=s,native_invalid=invalid,
                                native_top300_common=common,**metrics([n,*f.sum(0)],st)))
                for group in ['All',density]+(['GE60'] if n>=60 else []):
                    stats.setdefault((group,s),np.zeros(6,dtype=int))[:] += st
            for a,b in zip(TOP,TOP[1:]+['all']):
                if (flags[a] & ~flags[b]).any():
                    raise ValueError('非嵌套覆盖')
            if (flags['filtered'] & ~flags['final']).any():
                raise ValueError('过滤后覆盖异常')
            flat = np.hstack(list(flags.values())).astype(int)
            for i,(c,*box) in enumerate(gt):
                writer.writerow([path.name,i,density,SIZE[size[i]],NAMES[int(c)],area[i],*box,*flat[i]])
            if density in ('Normal','Dense') and density not in examples:
                examples[density] = (img,gt,flags,path.name)
            groups = dict(All=np.ones(n,bool),GE60=np.full(n,n>=60),**{density:np.ones(n,bool)})
            groups.update({k:size==i for i,k in enumerate(SIZE)})
            groups.update({k:gt[:,0]==i for i,k in enumerate(NAMES)})
            # 四种状态按同一图像中的标签行对齐
            change = list(compare(flags))
            states = np.column_stack([2*x.astype(int)+y for _,_,x,y in change])
            for group,sel in groups.items():
                if not sel.any():
                    continue
                totals.setdefault(group,np.zeros((len(STAGES),6),int))[:] += np.column_stack(
                    (np.full(len(STAGES),sel.sum()),flat[sel].sum(0).reshape(-1,5)))
                transitions.setdefault(group,np.zeros((len(change),4),int))[:] += np.stack(
                    [(states[sel]==v).sum(0) for v in (3,2,1,0)],axis=1)
            if j%100==0:
                print(j,ngt,flush=True)
    for handle in probe.hooks:
        handle.remove()
    table(out/'per_image.csv',per)
    trans, rows = [], {}
    for kind,groups in GROUPS.items():
        data = []
        for g in groups:
            for s,counts in zip(STAGES,totals.get(g,np.zeros((len(STAGES),6)))):
                st = stats.get((g,s),[0]*6) if kind in ('overall','density') else None
                rows[g,s] = dict(group=g,stage=s,**metrics(counts,st))
                data.append(rows[g,s])
            for (a,b,_,_),values in zip(change,transitions.get(g,np.zeros((len(change),4)))):
                kept,lost,gained,missed = map(int,values)
                if sum(values)!=rows[g,'all']['gt']:
                    raise ValueError(g)
                trans.append(dict(dimension=kind,group=g,before=a,after=b,kept=kept,lost=lost,
                                  gained=gained,missed_both=missed,loss_rate=ratio(lost,kept+lost)))
        table(out/('coverage.csv' if kind=='overall' else kind+'_analysis.csv'),data)
    table(out/'transitions.csv',trans)
    table(out/'scale_distribution.csv',[{k:v for k,v in rows[g,s].items() if k in ('group','stage','queries') or k.startswith('P')}
                                        for g in ['All',*DENS] for s in STAGES])
    return ngt,rows,trans,examples

def report(out,ngt,rows,trans,examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def finish(name):
        plt.tight_layout()
        for ext in ('png','pdf'):
            plt.savefig(out/f'{name}.{ext}',dpi=320,bbox_inches='tight')
        plt.close()

    for key,label in [('iou50','GT coverage'),('duplicate_ratio','Duplicates / foreground')]:
        plt.figure(figsize=(7,4))
        for f in (FLAGS[:4] if key=='iou50' else [key]):
            plt.plot(KS,[rows['All',s][f] for s in TOP],'.-',label=f)
        plt.xlabel('Fixed ranking K')
        plt.ylabel(label)
        plt.legend()
        plt.grid(alpha=.25)
        finish('topk_'+key)
    base = np.zeros(len(TOP))
    for p in ['P3','P4','P5']:
        v = [rows['All',s][p+'_ratio'] for s in TOP]
        plt.bar(TOP,v,bottom=base,label=p)
        base += v
    plt.ylabel('Share of selected queries')
    plt.xticks(rotation=35)
    plt.legend()
    finish('levels')
    for name,groups in [('density',DENS[1:]),('size',SIZE)]:
        stages = ['all','top300','native','D1','D2','final','filtered']
        for g in groups:
            plt.plot(stages,[rows[g,s]['iou50'] for s in stages],'o-',label=g)
        plt.ylabel('GT coverage at IoU 0.5')
        plt.legend()
        plt.grid(alpha=.25)
        finish(name)
    pairs = [r for r in trans if r['group']=='All' and (r['before'],r['after']) in PAIRS]
    y = np.arange(len(pairs))
    for shift,k in [(-.2,'lost'),(.2,'gained')]:
        plt.barh(y+shift,[r[k] for r in pairs],height=.38,label=k)
    plt.yticks(y,[r['before']+' → '+r['after'] for r in pairs])
    plt.xlabel('GT count')
    plt.legend()
    finish('changes')
    for group,(img,gt,flags,file) in examples.items():
        fig,axes = plt.subplots(1,4,figsize=(14,4))
        for ax,s in zip(axes,['all','top300','final','filtered']):
            ax.imshow(img[:,:,::-1],extent=(0,256,256,0))
            for (_,x,y,w,h),ok in zip(gt,flags[s][:,1]):
                ax.add_patch(plt.Rectangle(((x-w/2)*256,(y-h/2)*256),w*256,h*256,
                             fill=False,color='cyan' if ok else 'red',lw=.9))
            ax.set_title(s)
            ax.axis('off')
        fig.suptitle(f'{group} / {file}     Cyan = covered GT, red = missed GT (IoU 0.5)')
        finish('case_'+group)

    def get(g,a,b):
        return next(r for r in trans if (r['group'],r['before'],r['after'])==(g,a,b))

    def change(a,b):
        r = get('All',a,b)
        return f"保留 {r['kept']}，丢失 {r['lost']}，找回 {r['gained']}，均未覆盖 {r['missed_both']}"

    native = rows['All','native']
    text = ['# B0 验证集诊断',f'共 {ngt} 个 GT。正式精度见 training_summary.md。以下覆盖允许一框覆盖多个 GT，不能当作一对一检测召回率。',
            f"全部有效候选覆盖率为 {rows['All','all']['iou50']:.2%}。",
            '固定 Top-300 相对全部有效候选，'+change('all','top300')+'。',
            '固定 Top-300 转为原生选择，'+change('top300','native')+'。',
            f"原生前景候选 {native['foreground']}，重复 {native['duplicates']}，重复比例 {native['duplicate_ratio']}，利用率 {native['utilization']:.2%}。重复归属不能单独证明冗余有害。",
            '原生选择到 Decoder 最终输出，'+change('native','final')+'。',
            '最终定位到类别正确，'+change('final','final_class')+'。',
            '最终定位到置信度过滤，'+change('final','filtered')+'。',
            '过滤后定位到类别正确，'+change('filtered','filtered_class')+'。',
            '分类和置信度损失可能重叠。以下按每组 GT 总数计算，不把新找回的目标抵消掉。']
    steps = [('all','top300','候选排序'),('native','final','解码器'),
             ('final','filtered','置信度过滤'),('filtered','filtered_class','分类')]
    for g in ['All',*DENS[1:],*SIZE,*NAMES]:
        n = rows[g,'all']['gt']
        if not n:
            continue
        losses = [('初始定位未覆盖',rows[g,'all']['missed'])]
        losses.extend((name,get(g,a,b)['lost']) for a,b,name in steps)
        largest = max(v for _,v in losses)
        focus = '、'.join(k for k,v in losses if v==largest) if largest else '无'
        text.append(f"- {g}（{n}）"+'，'.join(f'{k} {v/n:.2%}' for k,v in losses)+f'。优先复核 {focus}。')
    text.append('优先级按阶段毛损失比例筛查，仅作为复核线索。初始遗漏可能在后续找回，比较时需结合 gained 和正式检测指标。')
    (out/'diagnosis_summary.md').write_text('\n\n'.join(text)+'\n')


def main():
    from ultralytics import RTDETR
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    paths = sorted(ROOT.glob('datasets/PanNuke/images/val/*.jpg'))
    if len(paths)!=2523:
        raise ValueError(len(paths))
    if args.smoke:
        paths = paths[:20]
    torch.cuda.set_per_process_memory_fraction(.25,0)
    model = RTDETR(str(args.weights)).model.float().cuda().eval()
    if [model.names[i] for i in range(5)]!=NAMES or model.model[-1].num_queries!=300:
        raise ValueError(model.names)
    data = analyze(model,paths,out)
    n,rows,trans,examples = data
    if not n or (not args.smoke and (n!=59872 or len(examples)!=2)):
        raise ValueError(n)
    if not rows['All','all']['covered'] or not rows['All','final']['covered']:
        raise ValueError('异常零覆盖')
    for r in rows.values():
        if not all(np.isfinite(v) for v in r.values() if isinstance(v,float)):
            raise ValueError(r)
        if r['gt'] and not (0<=r['iou75']<=r['iou50']<=r['iou30']<=1 and r['class50']<=r['iou50']):
            raise ValueError(r)
    report(out,*data)
    save(out/'settings.json',dict(split='val',images=len(paths),gt=n,smoke=args.smoke,confidence=CONF,
         weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),imgsz=640,
         sizes_px2=[256,1024,4096],density=[1,60,100],classes=NAMES,stages=STAGES,
         flags=FLAGS,ks=KS,rank='stable descending maximum logit, valid anchors only',device=torch.cuda.get_device_name()))
    print('诊断成功',out,n,flush=True)


if __name__=='__main__':
    main()
