"""Audit converted PanNuke patches or profile a trained RT-DETR in evaluation mode."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['Neoplastic', 'Inflammatory', 'Connective', 'Dead', 'Epithelial']
SPLITS = ['train', 'val', 'test']


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')


def table(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def stats(values):
    if not len(values):
        return {}
    return dict(zip(['min', 'p05', 'median', 'p95', 'p99', 'max'],
                    np.percentile(values, [0, 5, 50, 95, 99, 100]).tolist()))


def boxes(x):
    return np.hstack((x[:, :2] - x[:, 2:] / 2, x[:, :2] + x[:, 2:] / 2))


def iou(a, b):
    a, b = boxes(a)[:, None], boxes(b)[None]
    lo = np.maximum(a[..., :2], b[..., :2])
    hi = np.minimum(a[..., 2:], b[..., 2:])
    inter = np.maximum(hi - lo, 0).prod(-1)
    area = lambda x: (x[..., 2:] - x[..., :2]).prod(-1)
    return inter / np.maximum(area(a) + area(b) - inter, 1e-12)


def read_pair(path, label):
    img = cv2.imread(str(path))
    if img is None or img.shape[:2] != (256, 256):
        raise ValueError('unreadable image or unexpected dimensions')
    rows = []
    for n, line in enumerate(label.read_text(encoding='utf8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            c, x, y, w, h = map(float, line.split())
            if c not in range(5) or not (w > 0 and h > 0 and
                    w/2 - 1e-6 <= x <= 1 - w/2 + 1e-6 and h/2 - 1e-6 <= y <= 1 - h/2 + 1e-6):
                raise ValueError
        except ValueError:
            raise ValueError(f'invalid YOLO label at line {n}')
        rows.append([c, x, y, w, h])
    gt = np.array(rows, dtype=float).reshape(-1, 5)
    if len(np.unique(gt, axis=0)) != len(gt):
        raise ValueError('duplicate class and box')
    return img, gt


def audit(args):
    report, issues, records, seen = {}, [], [], {}
    summary = json.loads((args.data / 'conversion_summary.json').read_text(encoding='utf8'))
    for fold, split in enumerate(SPLITS, 1):
        images = args.data / 'images' / split
        labels = args.data / 'labels' / split
        expected = summary['folds'][split]
        stems = {f'fold{fold}_{i:04d}' for i in range(expected['images'])}
        for folder, ext in [(images, '.jpg'), (labels, '.txt')]:
            actual = {p.stem for p in folder.glob('*' + ext)}
            for name in sorted(actual ^ stems):
                issues.append([str(folder / (name + ext)), 'unexpected' if name in actual else 'missing'])
        counts, sizes, distances, overlaps = [], [], [], []
        classes = np.zeros(5, dtype=int)
        samples = {}
        for name in sorted(stems):
            path, label = images / (name + '.jpg'), labels / (name + '.txt')
            if not path.exists() or not label.exists():
                continue
            try:
                img, gt = read_pair(path, label)
            except (ValueError, OSError, cv2.error) as error:
                issues.append([str(path), str(error)])
                continue
            digest = hashlib.sha256(img.tobytes()).hexdigest()
            if digest in seen:
                issues.append([str(path), 'same pixels as ' + seen[digest]])
            seen[digest] = str(path)
            n = len(gt)
            counts.append(n)
            classes += np.bincount(gt[:, 0].astype(int), minlength=5)
            xywh = gt[:, 1:] * 256
            sizes.extend(xywh[:, 2:])
            if n > 1:
                dist = cdist(xywh[:, :2], xywh[:, :2])
                np.fill_diagonal(dist, np.inf)
                distances.extend(dist.min(1))
                pair = iou(xywh, xywh)
                np.fill_diagonal(pair, 0)
                overlaps.extend(pair.max(1))
            records.append(dict(split=split, image=name, gt=n, **dict(zip(NAMES,
                                np.bincount(gt[:, 0].astype(int), minlength=5)))))
            kind = 'empty' if not n else 'dense' if n >= 60 else 'normal'
            if kind not in samples or (kind == 'dense' and n > samples[kind]):
                samples[kind] = n
                for c, rect in zip(gt[:, 0], boxes(xywh).round().astype(int)):
                    cv2.rectangle(img, tuple(rect[:2]), tuple(rect[2:]), (0, 255, 0), 1)
                    cv2.putText(img, str(int(c)), tuple(rect[:2]), 0, .32, (0, 0, 255))
                if not cv2.imwrite(str(args.out / f'{split}_{kind}.png'), img):
                    raise IOError('could not save overlay')
        w, h = np.array(sizes).reshape(-1, 2).T
        item = dict(images=len(counts), empty_images=counts.count(0), instances=int(classes.sum()),
                    instances_per_class=dict(zip(NAMES, classes.tolist())), gt_per_image=stats(counts),
                    width_px=stats(w), height_px=stats(h), area_px2=stats(w*h),
                    nearest_center_px=stats(distances), max_other_iou=stats(overlaps),
                    over_300=sum(x > 300 for x in counts))
        for key in ['images', 'empty_images', 'instances_per_class']:
            if item[key] != expected[key]:
                issues.append([split, 'conversion summary mismatch: ' + key])
        report[split] = item
        print(split, item['gt_per_image'], flush=True)
    save(args.out / 'audit.json', dict(splits=report, issues=issues))
    table(args.out / 'images.csv', records)
    if issues:
        raise SystemExit(f'{len(issues)} issues, inspect audit.json before interpreting statistics')


def measure(pred, gt, radius):
    if not len(gt) or not len(pred):
        return Counter(gt=len(gt), queries=len(pred), hit30=0, hit50=0, class50=0,
                       center=0, foreground=0, repeats=0)
    overlap = iou(pred[:, :4], gt[:, 1:])
    best = overlap.max(0)
    targets = overlap.argmax(1)[overlap.max(1) >= .5]
    same = pred[:, 4, None] == gt[None, :, 0]
    dist = cdist(pred[:, :2], gt[:, 1:3]) * 256
    return Counter(gt=len(gt), queries=len(pred), hit30=int((best >= .3).sum()),
                   hit50=int((best >= .5).sum()), class50=int(((overlap >= .5) & same).any(0).sum()),
                   center=int((dist.min(0) <= radius).sum()), foreground=len(targets),
                   repeats=len(targets) - len(np.unique(targets)))


def profile(args):
    import torch
    sys.path.insert(0, str(ROOT))
    from ultralytics import RTDETR

    if not args.weights or not args.weights.is_file():
        raise SystemExit('Specify --weights pointing to a trained PanNuke best.pt')
    model = RTDETR(str(args.weights)).model.float().to(args.device).eval()
    head = model.model[-1]
    names = model.names
    if [names[i] for i in range(len(names))] != NAMES:
        raise ValueError(f'checkpoint classes do not match PanNuke: {names}')
    cache = {}

    def inputs(module, args_in):
        cache['shapes'] = [tuple(x.shape[-2:]) for x in args_in[0]]

    def scores(module, args_in, output):
        cache.update(features=args_in[0], logits=output)

    def capture(module, args_in, output):
        cache['output'] = output

    handles = [head.register_forward_pre_hook(inputs),
               head.enc_score_head.register_forward_hook(scores),
               head.register_forward_hook(capture)]
    paths = sorted((args.data / 'images' / args.split).glob('*.jpg'))
    if not paths:
        raise FileNotFoundError('no split images')
    totals, rows = {}, []
    ks = sorted(set(args.k + [head.num_queries]))
    try:
        with torch.no_grad():
            for i, path in enumerate(paths[:args.limit], 1):
                img, gt = read_pair(path, args.data / 'labels' / args.split / (path.stem + '.txt'))
                rgb = cv2.resize(img, (args.imgsz, args.imgsz), interpolation=cv2.INTER_LINEAR)
                x = torch.from_numpy(rgb[:, :, ::-1].copy()).permute(2, 0, 1)[None]
                cache.clear()
                model(x.to(args.device).float() / 255)
                shapes, feats = cache['shapes'], cache['features']
                anchors, valid = head._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
                logits = cache['logits'][0]
                candidates = (head.enc_bbox_head(feats) + anchors).sigmoid()[0]
                final, raw = cache['output']
                if not all(torch.isfinite(z).all() for z in (logits, candidates, final)):
                    raise ValueError(f'nonfinite predictions: {path}')
                def pack(b, s):
                    return torch.cat((b, s.argmax(-1, keepdim=True).float()), -1).cpu().numpy()
                pred = pack(candidates, logits)
                native = pack(raw[2][0], raw[3][0])
                decoded = pack(final[0, :, :4], final[0, :, 4:])
                conf = final[0, :, 4:].amax(-1).cpu().numpy()
                order = np.argsort(-logits.amax(-1).cpu().numpy(), kind='stable')
                valid_np = valid.reshape(-1).cpu().numpy()
                order = order[valid_np[order]]
                levels = np.concatenate([np.full(h*w, args.imgsz // h) for h, w in shapes])
                density = 'empty' if not len(gt) else 'dense' if len(gt) >= 60 else 'normal'
                def record(stage, boxes_in, idx=None):
                    counts = measure(boxes_in, gt, args.radius)
                    for stride in np.unique(levels):
                        counts[f'stride_{stride}'] = int((levels[idx] == stride).sum()) if idx is not None else 0
                    rows.append(dict(image=path.stem, density=density, stage=stage, **counts))
                    for group in ('all', density):
                        totals.setdefault((stage, group), Counter()).update(counts)
                    return counts['hit50']
                previous = 0
                for k in ks + [None]:
                    if k and k > len(order):
                        continue
                    idx = order[:k]
                    hits = record(f'top_{k}' if k else 'all_valid', pred[idx], idx)
                    if hits < previous:
                        raise RuntimeError(f'non-monotonic coverage: {path}')
                    previous = hits
                record('native_encoder', native)
                record('decoder_all', decoded)
                record('decoder_filtered', decoded[conf >= args.conf])
                if i % 100 == 0:
                    print(i, path.name, flush=True)
    finally:
        for handle in handles:
            handle.remove()
    table(args.out / 'per_image.csv', rows)
    summary = []
    for (stage, group), count in totals.items():
        row = dict(stage=stage, group=group, **count)
        for key in ['hit30', 'hit50', 'class50', 'center']:
            row[key + '_coverage'] = count[key] / count['gt'] if count['gt'] else None
        row['repeat_fraction'] = count['repeats'] / count['foreground'] if count['foreground'] else None
        summary.append(row)
    table(args.out / 'coverage.csv', summary)
    save(args.out / 'settings.json', dict(**{k: str(v) for k, v in vars(args).items()},
                                        images=i, native_queries=head.num_queries, shapes=shapes,
                                        valid_candidates=len(order), skipped_k=[k for k in ks if k > len(order)]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['audit', 'topk'])
    p.add_argument('--data', type=Path, default=ROOT / 'datasets/PanNuke')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--weights', type=Path)
    p.add_argument('--split', choices=SPLITS, default='val')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--limit', type=int)
    p.add_argument('--k', type=int, nargs='+', default=[50, 100, 200, 300, 400, 500, 600, 900])
    p.add_argument('--radius', type=float, default=12)
    p.add_argument('--conf', type=float, default=.25)
    args = p.parse_args()
    if (args.imgsz <= 0 or args.imgsz % 32 or min(args.k) <= 0 or
            (args.limit is not None and args.limit <= 0) or not 0 <= args.conf <= 1 or not args.radius > 0):
        p.error('check image size (multiple of 32), k, limit, confidence and radius')
    cfg = yaml.safe_load((args.data / 'pannuke.yaml').read_text(encoding='utf8'))
    if (cfg['nc'] != 5 or [cfg['names'][i] for i in range(5)] != NAMES or
            any(cfg[s] != 'images/' + s for s in SPLITS)):
        p.error('unexpected PanNuke class order or split layout')
    args.out.mkdir(parents=True, exist_ok=False)
    (audit if args.mode == 'audit' else profile)(args)
    print(args.out)
