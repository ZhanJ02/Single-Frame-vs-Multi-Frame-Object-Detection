"""Seven-frame, center-target VisDrone VID training; custom state-dict checkpoints.
Tested interfaces target ultralytics 8.4.0. See README before training.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

VEHICLES = {4, 5, 6, 9}


class TemporalAdapter(nn.Module):
    """Order-aware spatial attention over seven feature maps + center residual."""
    def __init__(self, channels, hidden=32):
        super().__init__()
        self.score = nn.Sequential(nn.Conv2d(channels * 2, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, 1, 1))
        self.position = nn.Parameter(torch.zeros(1, 7, 1, 1, 1))
        self.refine = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                                    nn.SiLU(), nn.Conv2d(channels, channels, 1))
        # Start exactly at center-frame features, preserving the baseline input.
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, x):
        b, t, c, h, w = x.shape
        center = x[:, 3]
        pairs = torch.cat((x, center[:, None].expand_as(x)), 2).reshape(b*t, 2*c, h, w)
        weights = (self.score(pairs).reshape(b, t, 1, h, w) + self.position).softmax(1)
        context = (weights * (x - center[:, None])).sum(1)
        return center + self.refine(context)


class TemporalYOLO(nn.Module):
    def __init__(self, weights='yolo26m.pt', hidden=32, unfreeze=False, device='cpu'):
        super().__init__()
        from ultralytics.nn.tasks import DetectionModel
        from copy import deepcopy
        pretrained = YOLO(weights).model
        # Rebuild single-class head; matching pretrained backbone/neck/regression weights transfer.
        self.base = DetectionModel(deepcopy(pretrained.yaml), ch=3, nc=1, verbose=False)
        self.base.load(pretrained)
        self.base.names = {0: 'vehicle'}
        self.base.args = get_cfg()
        self.base.to(device)
        self.head = self.base.model[-1]
        channels = []
        def capture(module, args):
            channels.extend(f.shape[1] for f in args[0])
        handle = self.head.register_forward_pre_hook(capture)
        self.base.eval()
        with torch.no_grad():
            self.base(torch.zeros(1, 3, 256, 256, device=device))
        handle.remove()
        if len(channels) != 3:
            raise RuntimeError(f'Expected three head input scales, got {channels}')
        self.adapters = nn.ModuleList(TemporalAdapter(c, hidden) for c in channels).to(device)
        self._batch = None
        self.head.register_forward_pre_hook(self._fuse)
        self.unfreeze = unfreeze
        for param in self.base.parameters():
            param.requires_grad_(unfreeze)
        for param in self.head.parameters():
            param.requires_grad_(True)
        # Keep fixed DFL integral projections frozen, when present.
        for name, param in self.base.named_parameters():
            if '.dfl.' in name:
                param.requires_grad_(False)

    def _fuse(self, module, args):
        if self._batch is None:
            return
        features = [a(f.reshape(self._batch, 7, *f.shape[1:])) for a, f in zip(self.adapters, args[0])]
        return (features, *args[1:])

    def train(self, mode=True):
        super().train(mode)
        if mode and not self.unfreeze:
            # Frozen backbone/neck also keep their pretrained BN statistics.
            self.base.eval()
            self.head.train()
        return self

    def forward(self, images):
        if images.ndim != 5 or images.shape[1:3] != (7, 3):
            raise ValueError('Expected [batch,7,3,height,width]')
        self._batch = images.shape[0]
        try:
            return self.base(images.flatten(0, 1))
        finally:
            self._batch = None

    def loss(self, batch):
        preds = self(batch['img'])
        loss_batch = dict(batch, img=batch['img'][:, 3])
        loss, items = self.base.loss(loss_batch, preds=preds)
        return loss.sum() / len(batch['img']), items


def read_annotations(path):
    rows = np.loadtxt(path, delimiter=',', ndmin=2) if path.stat().st_size else np.empty((0, 10))
    if rows.shape[1] != 10 or not np.isfinite(rows).all():
        raise ValueError(f'Expected finite ten-column VID annotations: {path}')
    result = {}
    for frame, track, x, y, w, h, score, cls, trunc, occ in rows:
        if frame < 1 or frame != int(frame) or w <= 0 or h <= 0:
            raise ValueError(f'Invalid annotation in {path}')
        if score == 0 or cls in (0, 11):
            result.setdefault(int(frame), [[], []])[1].append([x, y, x+w, y+h])
        elif int(cls) in VEHICLES:
            result.setdefault(int(frame), [[], []])[0].append([x, y, x+w, y+h])
    return result


class VideoDataset(Dataset):
    def __init__(self, root, size, augment=False, stride=1):
        self.root, self.size, self.augment = Path(root), size, augment
        self.samples, self.names = [], set()
        for folder in sorted((self.root/'sequences').iterdir()):
            if not folder.is_dir():
                continue
            paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
            ids = [int(p.stem) for p in paths]
            if not paths or any(y-x != 1 for x, y in zip(ids, ids[1:])):
                raise ValueError(f'Expected consecutive numbered frames in {folder}')
            labels = read_annotations(self.root/'annotations'/(folder.name+'.txt'))
            if set(labels)-set(ids):
                raise ValueError(f'Annotations reference missing images: {folder}')
            self.names.add(folder.name)
            for i in range(0, len(paths), stride):
                window = [paths[min(max(i+d, 0), len(paths)-1)] for d in range(-3, 4)]
                self.samples.append((window, labels.get(ids[i], [[], []])))
        if not self.samples:
            raise ValueError(f'No frames in {root}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        paths, (boxes, ignored) = self.samples[i]
        images, shape = [], None
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                raise RuntimeError(f'Cannot read {path}')
            h, w = image.shape[:2]
            if shape is not None and shape != (h, w):
                raise ValueError('Frame dimensions changed within a window')
            shape = h, w
            ratio = min(self.size/h, self.size/w)
            rh, rw = round(h*ratio), round(w*ratio)
            left, top = (self.size-rw)//2, (self.size-rh)//2
            image = cv2.resize(image, (rw, rh))
            canvas = np.full((self.size, self.size, 3), 114, np.uint8)
            canvas[top:top+rh, left:left+rw] = image
            images.append(canvas[:, :, ::-1])
        def transform(items):
            a = np.asarray(items, dtype=np.float32).reshape(-1, 4).copy()
            a[:, [0, 2]] = a[:, [0, 2]] * (rw/w) + left
            a[:, [1, 3]] = a[:, [1, 3]] * (rh/h) + top
            return a.clip(0, self.size)
        boxes, ignored = transform(boxes), transform(ignored)
        images = np.stack(images)
        if self.augment and random.random() < .5:
            images = images[:, :, ::-1]
            for a in (boxes, ignored):
                a[:, [0, 2]] = self.size - a[:, [2, 0]]
        if self.augment:
            # Same photometric change across every frame.
            images = np.clip(images.astype(np.float32)*random.uniform(.85, 1.15), 0, 255).astype(np.uint8)
        xywh = boxes.copy()
        xywh[:, :2] = (boxes[:, :2]+boxes[:, 2:])/2
        xywh[:, 2:] = boxes[:, 2:]-boxes[:, :2]
        return dict(img=torch.from_numpy(images.transpose(0, 3, 1, 2).copy()),
                    bboxes=torch.from_numpy(xywh/self.size), gt=boxes, ignored=ignored,
                    path=str(paths[3]))


def collate(samples):
    counts = [len(s['bboxes']) for s in samples]
    return dict(img=torch.stack([s['img'] for s in samples]),
                bboxes=torch.cat([s['bboxes'] for s in samples]),
                cls=torch.zeros(sum(counts), 1),
                batch_idx=torch.cat([torch.full((n,), i) for i, n in enumerate(counts)]),
                gt=[s['gt'] for s in samples], ignored=[s['ignored'] for s in samples])


def counts(pred, gt, ignored, iou=.5):
    used, tp, fp = set(), 0, 0
    for row in sorted(pred, key=lambda p: -p[4]):
        box = row[:4]
        if len(gt):
            intersection = np.maximum(0, np.minimum(box[2:], gt[:, 2:])-np.maximum(box[:2], gt[:, :2])).prod(1)
            union = np.maximum(0, box[2:]-box[:2]).prod()+np.maximum(0, gt[:, 2:]-gt[:, :2]).prod(1)-intersection
            overlap = intersection/np.maximum(union, 1e-9)
            for j in used:
                overlap[j] = -1
            j = int(overlap.argmax())
            if overlap[j] >= iou:
                used.add(j); tp += 1; continue
        if len(ignored):
            intersection = np.maximum(0, np.minimum(box[2:], ignored[:, 2:])-np.maximum(box[:2], ignored[:, :2])).prod(1)
            if (intersection/max(np.maximum(0, box[2:]-box[:2]).prod(), 1e-9) >= .5).any():
                continue
        fp += 1
    return np.array([tp, fp, len(gt)-len(used)], dtype=np.int64)


@torch.no_grad()
def validate(model, loader, device, thresholds, iou):
    model.eval()
    totals = {c: np.zeros(3, dtype=np.int64) for c in thresholds}
    for batch in loader:
        output = model(batch['img'].to(device).float()/255)
        # YOLO26 end-to-end [B,N,6] and conventional [B,4+nc,N] supported.
        predictions = non_max_suppression(output, conf_thres=min(thresholds), iou_thres=.7,
                                             max_det=300, nc=1, end2end=bool(model.base.end2end))
        for prediction, gt, ignored in zip(predictions, batch['gt'], batch['ignored']):
            pred = prediction.cpu().numpy()
            for c in thresholds:
                totals[c] += counts(pred[pred[:, 4] >= c], gt, ignored, iou)
    rows = []
    for c, (tp, fp, fn) in totals.items():
        rows.append(dict(confidence=c, TP=int(tp), FP=int(fp), FN=int(fn),
                         precision=float(tp/max(tp+fp, 1)), recall=float(tp/max(tp+fn, 1)),
                         f1=float(2*tp/max(2*tp+fp+fn, 1))))
    return max(rows, key=lambda r:r['f1']), rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train-root', type=Path, required=True)
    p.add_argument('--val-root', type=Path, required=True)
    p.add_argument('--weights', default='yolo26m.pt')
    p.add_argument('--output', type=Path, default=Path('Temporal7_VisDrone'))
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch', type=int, default=1, help='Windows per batch; each contains seven frames')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--hidden', type=int, default=32)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--train-stride', type=int, default=1)
    p.add_argument('--match-iou', type=float, default=.5)
    p.add_argument('--unfreeze-backbone', action='store_true')
    p.add_argument('--resume', type=Path)
    p.add_argument('--smoke-test', action='store_true', help='One real training batch + adapter gradient check, no training run')
    args = p.parse_args()
    if args.imgsz % 32 or min(args.batch, args.epochs, args.train_stride) < 1:
        p.error('Use positive batch/epochs/stride and imgsz divisible by 32')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; install CUDA-enabled PyTorch or use --device cpu')
    torch.backends.cudnn.benchmark = False
    train = VideoDataset(args.train_root, args.imgsz, True, args.train_stride)
    val = VideoDataset(args.val_root, args.imgsz)
    if train.names & val.names:
        raise ValueError('Train/val share sequence names; use disjoint splits')
    train_loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate)
    val_loader = DataLoader(val, batch_size=1, num_workers=args.workers, collate_fn=collate)
    model = TemporalYOLO(args.weights, args.hidden, args.unfreeze_backbone, device).to(device)
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr*.1)
    start, best_f1, stale = 0, -1., 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        for key in ('imgsz', 'hidden', 'unfreeze_backbone', 'epochs', 'train_stride', 'match_iou'):
            if checkpoint['args'][key] != vars(args)[key]:
                raise ValueError(f'Resume requires original {key}={checkpoint["args"][key]}')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer']); scheduler.load_state_dict(checkpoint['scheduler'])
        start, best_f1, stale = checkpoint['epoch']+1, checkpoint['best_f1'], checkpoint['stale']
        random.setstate(checkpoint['python_rng']); np.random.set_state(checkpoint['numpy_rng'])
        torch.set_rng_state(checkpoint['torch_rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([x.cpu() for x in checkpoint['cuda_rng']])
    model.base.args.epochs = args.epochs
    model.base.criterion = model.base.init_criterion()
    if hasattr(model.base.criterion, 'update'):
        for _ in range(start):
            model.base.criterion.update()
    args.output.mkdir(parents=True, exist_ok=True)
    import ultralytics
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    config.update(torch_version=torch.__version__, ultralytics_version=ultralytics.__version__,
                  frames=7, target='center (index 3)', classes={'0':'vehicle'})
    (args.output/'config.json').write_text(json.dumps(config, indent=2))
    print(f'{len(train)} training windows; {len(val)} validation windows. Device={device}', flush=True)
    print('Trainable: adapters + detection head' if not args.unfreeze_backbone else 'Trainable: entire model + adapters', flush=True)
    thresholds = [.05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9]
    for epoch in range(start, args.epochs):
        model.train(); losses = []; started = time.perf_counter()
        for step, batch in enumerate(train_loader):
            for key in ('img', 'bboxes', 'cls', 'batch_idx'):
                batch[key] = batch[key].to(device)
            batch['img'] = batch['img'].float()/255
            optimizer.zero_grad(set_to_none=True)
            loss, items = model.loss(batch)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            if args.smoke_test:
                grads = [v.grad for v in model.adapters.parameters() if v.grad is not None]
                if not any(g.abs().sum() > 0 for g in grads):
                    raise RuntimeError('No nonzero adapter gradient: inspect installed Ultralytics loss/head version')
                optimizer.step()
                print('PASS: seven-frame forward, single-class loss, backward, nonzero adapter gradient, optimizer step')
                return
            nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step(); losses.append(float(loss.detach()))
            if step % 50 == 0:
                print(f'Epoch {epoch+1}/{args.epochs}, batch {step+1}/{len(train_loader)}, loss={losses[-1]:.4f}', flush=True)
        best, sweep = validate(model, val_loader, device, thresholds, args.match_iou)
        scheduler.step()
        if hasattr(model.base.criterion, 'update'):
            model.base.criterion.update()
        improved = best['f1'] > best_f1
        best_f1, stale = (best['f1'], 0) if improved else (best_f1, stale+1)
        row = dict(epoch=epoch+1, train_loss=float(np.mean(losses)), **best, seconds=time.perf_counter()-started)
        log = args.output/'history.csv'
        with log.open('a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0: writer.writeheader()
            writer.writerow(row)
        checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            epoch=epoch, best_f1=best_f1, stale=stale, args=config, val=best,
            python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
        # Atomic replace protects the previous complete checkpoint if interrupted while saving.
        def save(name):
            temp = args.output/(name+'.tmp'); torch.save(checkpoint, temp); temp.replace(args.output/name)
        save('last.pt')
        if improved:
            save('best.pt')
            (args.output/'best_validation.json').write_text(json.dumps(dict(**best, sweep=sweep), indent=2))
        print(json.dumps(row), flush=True)
        if stale >= args.patience:
            print('Early stopping'); break


if __name__ == '__main__':
    main()
