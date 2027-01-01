"""B0 单卡入口。由 run_b0.py 选择空闲设备后调用。"""
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONTINUOUS = os.environ.get('B0_CONTINUOUS') == '1'
NAME = 'pannuke_rtdetr_r18_b0' + ('_continuous' if CONTINUOUS else '')
RUN = ROOT / 'runs/train' / NAME
CFG = 'ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml'
PT = 'weights/rtdetr-r18.pt'
ARGS = dict(data='datasets/PanNuke/pannuke.yaml', imgsz=640, epochs=300, batch=4,
            workers=4, cache=False, patience=0, optimizer='AdamW', lr0=.0001, lrf=1.,
            cos_lr=False, warmup_epochs=2000, seed=0, deterministic=True, amp=False,
            save=True, save_period=-1, val=True, plots=True, project='runs/train', name=NAME)


def now():
    return datetime.now().astimezone().isoformat()


def command(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, default=str, ensure_ascii=False, allow_nan=False))


def results():
    with (RUN / 'results.csv').open() as f:
        rows = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    if not all(math.isfinite(v) for row in rows for v in row.values()):
        raise ValueError('结果含非有限值')
    return rows


def reserve_cuda(torch):
    """同一训练进程、默认流内预热大小块缓存，不持有占位张量。"""
    mib = 2**20
    if torch.cuda.device_count() != 1:
        raise RuntimeError("连续训练要求只暴露一张 GPU")
    free, total = torch.cuda.mem_get_info(0)
    if free < 10*1024*mib:
        raise RuntimeError("显存不足，取消本次启动")
    # 256 MiB 小块池，5888 MiB 大块池。释放后由原生分配器复用。
    small = [torch.empty(mib, dtype=torch.uint8, device='cuda:0') for _ in range(256)]
    large = torch.empty(5888*mib, dtype=torch.uint8, device='cuda:0')
    del small, large
    torch.cuda.synchronize(0)
    cached = (torch.cuda.memory_reserved(0)-torch.cuda.memory_allocated(0)) / mib
    if cached < 6144:
        raise RuntimeError(f'未建立足量缓存，实际 {cached} MiB')
    info = dict(time=now(), pid=os.getpid(), requested_mib=6144, cached_mib=cached,
                free_before_mib=free/mib, total_mib=total/mib)
    print('CUDA 缓存预热完成',info,flush=True)
    torch.cuda.reset_peak_memory_stats(0)
    return info


def main():
    os.chdir(ROOT)
    resume = sys.argv[1:] == ['--resume']
    if CONTINUOUS and resume:
        raise ValueError('连续实验禁止断点续训')
    if RUN.exists() and not resume:
        raise FileExistsError(RUN)
    import torch
    if os.getenv("B0_MEMORY_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["B0_MEMORY_FRACTION"]), 0)
    cache_start = reserve_cuda(torch) if CONTINUOUS else None
    import yaml
    import ultralytics
    from ultralytics import RTDETR
    from ultralytics.utils.torch_utils import get_flops
    from audit.pannuke import NAMES

    if Path(ultralytics.__file__).resolve() != ROOT / 'ultralytics/__init__.py':
        raise RuntimeError(ultralytics.__file__)
    data = yaml.safe_load(Path(ARGS['data']).read_text())
    if (Path(data['path']).resolve() != ROOT / 'datasets/PanNuke' or
            data['names'] != dict(enumerate(NAMES)) or data['nc'] != 5 or
            any(data[k] != 'images/' + k for k in ('train', 'val'))):
        raise ValueError(data)
    if hashlib.sha256(Path(PT).read_bytes()).hexdigest() != '09d2bb02597162b10e7ef9a1f4146bd20fb638589579dcf73a67dcac21df5713':
        raise ValueError('初始权重校验不符')
    start = now()
    net = RTDETR(CFG)
    if resume:
        from ultralytics.models.rtdetr.train import RTDETRTrainer
        last = RUN/'weights/last.pt'
        rows = results()
        start_epoch = len(rows)
        if not 0 < start_epoch < 300 or [r['epoch'] for r in rows]!=list(range(1,start_epoch+1)):
            raise ValueError('断点轮次不连续')
        meta = json.loads((RUN/'runtime.json').read_text())
        if any(meta['args'][k]!=v for k,v in ARGS.items()):
            raise ValueError('训练参数与原运行不符')
        original_args = (RUN/'args.yaml').read_bytes()

        class ResumeTrainer(RTDETRTrainer):
            def check_resume(self, overrides):
                self.args.save_dir = str(RUN)
                self.resume = True

            def setup_model(self):
                ck = torch.load(last,map_location='cpu',weights_only=False)
                if ck['epoch']+1!=start_epoch or any(ck[k] is None for k in ('optimizer','ema','model')):
                    raise ValueError('断点缺失状态或与 CSV 不符')
                self.model = self.get_model(cfg=ck['model'].yaml,weights=ck['model'].float())
                return ck
    else:
        net.load(PT)
        source = (net.ckpt.get('ema') or net.ckpt['model']).float()
        state = source.state_dict()

    def record(t):
        if Path(t.save_dir).resolve() != RUN:
            raise RuntimeError(t.save_dir)
        head = t.model.model[-1]
        if (head.nc, head.num_queries, len(head.decoder.layers), head.f) != (5, 300, 3, [19, 22, 25]):
            raise ValueError('结构与 B0 不符')
        if resume:
            if t.start_epoch!=start_epoch or not t.optimizer.state or not t.ema.updates:
                raise ValueError('断点恢复失败')
            meta.setdefault('resumptions',[]).append(dict(time=now(),after=start_epoch,
                  old_pid=meta['pid'],pid=os.getpid(),device=os.getenv('CUDA_VISIBLE_DEVICES'),
                  ema_updates=t.ema.updates,commit=command('git','rev-parse','HEAD')))
            meta['pid'] = os.getpid()
            write(RUN/'runtime.json',meta)
            print('断点已恢复',meta['resumptions'][-1],flush=True)
            return
        params = dict(t.model.named_parameters())
        matched = [k for k, v in params.items() if k in state and state[k].shape == v.shape]
        if not matched or any(not torch.equal(params[k].detach().cpu(), state[k].cpu()) for k in matched):
            raise ValueError('预训练参数未完整迁移')
        scans = {}
        for split, loader, expected in [('train', t.train_loader, (2656, 63218)), ('val', t.test_loader, (2523, 59872))]:
            ds = loader.dataset
            counts = [len(x['cls']) for x in ds.labels]
            scans[split] = dict(images=len(ds), boxes=sum(counts), empty=counts.count(0))
            if (len(ds), sum(counts)) != expected:
                raise ValueError(scans)
        shutil.copyfile(CFG, RUN/'rtdetr-r18.yaml')
        (RUN/'model.txt').write_text(str(t.model))
        (RUN/'environment.txt').write_text(sys.version + '\n' + command(sys.executable, '-m', 'pip', 'list', '--format=freeze')+'\n')
        metadata = dict(cuda_prewarm=cache_start, memory_fraction=os.getenv("B0_MEMORY_FRACTION"), start=start, first_epoch=now(), pid=os.getpid(), commit=command('git','rev-parse','HEAD'),
                        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), gpu_name=torch.cuda.get_device_name(),
                        memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                        torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                        local_source=ultralytics.__file__, args=vars(t.args), scans=scans,
                        optimizer=str(t.optimizer), warmup_iteration_limit=t.args.warmup_epochs,
                        accumulate=t.accumulate, clip_norm=.1, transforms=str(t.train_loader.dataset.transforms),
                        pretrained=PT, original_nc=source.model[-1].nc, nc=head.nc,
                        matched_tensors=len(matched), matched_parameters=sum(params[k].numel() for k in matched),
                        excluded=sorted(set(params)-set(matched)), parameters=sum(p.numel() for p in params.values()),
                        gflops=get_flops(t.model,640))
        write(RUN/'runtime.json',metadata)
        print('迁移参数量', metadata['matched_parameters'], scans, flush=True)
        state.clear()

    def check_batch(t):
        if not torch.isfinite(t.loss).all() or not torch.isfinite(t.loss_items).all():
            raise FloatingPointError(f'第 {t.epoch+1} 轮损失异常')

    recorded = set()

    def epoch(t):
        import gc
        gc.collect()
        if t.epoch in recorded:  # 最佳权重复验时也会触发 on_fit_epoch_end
            return
        recorded.add(t.epoch)
        rows = results()
        if not rows or rows[-1]['epoch'] != t.epoch+1 or not all(p.is_file() and p.stat().st_size for p in (t.best,t.last)):
            raise RuntimeError('指标或检查点不完整')
        with (RUN/'progress.jsonl').open('a') as f:
            print(json.dumps(dict(time=now(),pid=os.getpid(),reserved_mib=torch.cuda.memory_reserved()/2**20,epoch=t.epoch+1,seconds=t.epoch_time,
                                  allocated_mib=torch.cuda.memory_allocated()/2**20,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                                  eta_hours=(time.time()-t.train_time_start)/(len(rows)-t.start_epoch)*(300-len(rows))/3600,
                                  metrics=rows[-1])),file=f)
    net.add_callback('on_train_start',record)
    net.add_callback('on_train_batch_end',check_batch)
    net.add_callback('on_fit_epoch_end',epoch)
    if resume:
        try:
            net.train(trainer=ResumeTrainer,resume=str(last),**ARGS)
        finally:
            (RUN/'args.yaml').write_bytes(original_args)
    else:
        net.train(**ARGS)
    if [r['epoch'] for r in results()] != list(range(1,301)):
        raise RuntimeError('训练未完整结束')
    if CONTINUOUS:
        history = [json.loads(x) for x in (RUN/'progress.jsonl').read_text().splitlines()]
        if [(x['epoch'],x['pid']) for x in history] != [(i,os.getpid()) for i in range(1,301)]:
            raise RuntimeError('非同一进程连续训练')
    write(RUN/'success.json',dict(finished=now(),epochs=300,pid=os.getpid(),continuous=CONTINUOUS,best_sha256=hashlib.sha256((RUN/'weights/best.pt').read_bytes()).hexdigest()))


if __name__ == '__main__':
    main()
