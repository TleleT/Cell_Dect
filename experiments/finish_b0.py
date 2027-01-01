"""等待 B0 完成，验证并导出结果。仅接收当前训练生成的成功标记。"""
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from train_baseline_r18 import ROOT, NAME, RUN, CONTINUOUS, results, now, write

CONTROL = ROOT/'runs'/('b0_continuous_control' if CONTINUOUS else 'b0_control')
DEST = ROOT/'experiments'/('B0_RTDETR_R18_continuous' if CONTINUOUS else 'B0_RTDETR_R18')
AUDIT = ROOT/'runs/audit'/NAME
BEST = RUN/'weights/best.pt'


def read(path):
    return json.loads(path.read_text())


def digest():
    return hashlib.sha256(BEST.read_bytes()).hexdigest()


def wait_training(pid):
    while True:
        proc = Path(f'/proc/{pid}')
        try:
            if b'train_baseline_r18.py' not in (proc/'cmdline').read_bytes():
                break
        except FileNotFoundError:
            break
        time.sleep(30)
    marker = read(RUN/'success.json')
    if CONTINUOUS and (not marker.get('continuous') or marker['pid'] != pid):
        raise RuntimeError('连续训练校验不通过')
    data = results()
    if (marker['epochs']!=300 or [r['epoch'] for r in data]!=list(range(1,301))
            or digest()!=marker['best_sha256']):
        raise RuntimeError('训练未完整成功或权重不匹配')
    return marker


def diagnose(out, smoke, sha):
    if not out.exists():
        subprocess.run([sys.executable,'-u','audit/b0.py','--weights',BEST,'--out',out]
                       + (['--smoke'] if smoke else []),check=True)
    meta = read(out/'settings.json')
    if (meta['weights_sha256']!=sha or meta['smoke']!=smoke or meta['split']!='val'
            or meta['images']!=(20 if smoke else 2523) or not meta['gt']
            or (not smoke and meta['gt']!=59872)):
        raise RuntimeError(meta)
    for file in ('coverage.csv','gt_coverage.csv','per_image.csv','transitions.csv','scale_distribution.csv',
                 'density_analysis.csv','size_analysis.csv','class_analysis.csv','diagnosis_summary.md'):
        if not (out/file).stat().st_size:
            raise ValueError(file)
    if not smoke:
        for base in ('topk_iou50','topk_duplicate_ratio','levels','density','size','changes','case_Dense','case_Normal'):
            for ext in ('png','pdf'):
                if not (out/f'{base}.{ext}').stat().st_size:
                    raise ValueError(base)


def export(marker,run):
    import torch
    ck = torch.load(BEST,map_location='cpu',weights_only=False)
    epoch = len(ck['train_results']['epoch'])
    if not 1<=epoch<=300:
        raise ValueError(epoch)
    vals = ck['train_metrics']
    lines = ['# PanNuke B0 训练结果',f"训练起止时间 {run['start']} 至 {marker['finished']}。",
             f"模型按项目验证集 fitness 选出，最佳权重来自第 {epoch}/300 轮。指标来自该轮验证集，未使用测试集。",
             f"训练启动时 HEAD 为 {run['commit']}。"]
    for k,v in vals.items():
        if k.startswith('metrics/'):
            if not math.isfinite(v):
                raise ValueError(k)
            lines.append(f'- {k} {v:.4%}')
    if len(lines)<7:
        raise ValueError(vals)
    files = []
    for name in ('args.yaml','environment.txt','results.csv','runtime.json','rtdetr-r18.yaml','success.json'):
        files.append((RUN/name,DEST/name))
    for name in ('coverage.csv','transitions.csv','scale_distribution.csv','density_analysis.csv',
                 'size_analysis.csv','class_analysis.csv','settings.json','diagnosis_summary.md'):
        files.append((AUDIT/name,DEST/'diagnosis'/name))
    for p in [*AUDIT.glob('*.pdf'),*AUDIT.glob('*.png'),*RUN.glob('*curve.png'),
              RUN/'results.png',RUN/'confusion_matrix.png',RUN/'confusion_matrix_normalized.png']:
        files.append((p,DEST/'figures'/p.name))
    for src,dst in files:
        if not 0<src.stat().st_size<10_000_000 or src.is_symlink():
            raise ValueError(src)
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(src,dst)
    summary = DEST/'training_summary.md'
    summary.write_text('\n\n'.join(lines)+'\n')
    return [str(p.relative_to(ROOT)) for p in [summary,*[dst for _,dst in files]]]


def publish(paths):
    env = dict(os.environ,GIT_TERMINAL_PROMPT='0')
    def git(*args):
        return subprocess.check_output(['git',*args],env=env,text=True).strip()
    if git('branch','--show-current')!='main' or git('remote','get-url','origin')!='https://github.com/TleleT/Cell_Dect.git':
        raise RuntimeError('仓库或分支不符')
    if git('rev-parse','HEAD')!=(CONTROL/'code_commit').read_text().strip():
        raise RuntimeError('分支已更新，需复核后同步')
    git('push','--dry-run','origin','HEAD:main')
    git('add','--',*paths)
    git('-c','user.name=B0 experiment','-c','user.email=b0@localhost','commit','--only',
        '-m','记录 B0 完整训练及验证集诊断结果','--',*paths)
    git('push','origin','HEAD:main')


def main():
    os.chdir(ROOT)
    lock = (CONTROL/'finish.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run = read(RUN/'runtime.json')
    os.environ['CUDA_VISIBLE_DEVICES'] = run['gpu']
    print(now(),'等待训练结束',run['pid'],flush=True)
    marker = wait_training(run['pid'])
    sha = marker['best_sha256']
    diagnose(AUDIT.with_name(NAME+'_smoke20'),True,sha)
    diagnose(AUDIT,False,sha)
    DEST.mkdir(exist_ok=True)
    paths = export(marker,run)
    if digest()!=sha:
        raise ValueError('权重已改变')
    write(CONTROL/'export.json',dict(time=now(),files=paths))
    (RUN/'weights/last.pt').unlink(missing_ok=True)
    print(now(),'诊断及报告已完成，已清理 last.pt',flush=True)
    if CONTINUOUS:
        print('连续实验轻量结果已导出，等待核对后同步',flush=True)
        return
    publish(paths)
    print(now(),'已同步 main',flush=True)


if __name__=='__main__':
    main()
