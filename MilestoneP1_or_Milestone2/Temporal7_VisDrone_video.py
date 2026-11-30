"""Seven-frame center-target VisDrone video and synchronized systems benchmark.
Model classes and letterboxing match the supplied Temporal7 training script.
"""
import argparse
import csv
import json
import platform
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import ultralytics
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

PROJECT = Path(r"C:\Users\zhanj\Single-Frame-vs-Multi-Frame-Object-Detection\MilestoneP1_or_Milestone2")
DEFAULT_MODEL = PROJECT / "Temporal7_VisDrone" / "best.pt"
DEFAULT_SEQUENCE = PROJECT / "VisDrone2019-VID-test-dev" / "sequences" / "uav0000201_00000_v"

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


def window_indices(index, length):
    return [min(max(index + offset, 0), length - 1) for offset in range(-3, 4)]


def letterbox(image, size):
    h, w = image.shape[:2]
    ratio = min(size / h, size / w)
    rh, rw = round(h * ratio), round(w * ratio)
    left, top = (size - rw) // 2, (size - rh) // 2
    resized = cv2.resize(image, (rw, rh))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + rh, left:left + rw] = resized
    return canvas[:, :, ::-1], (rw / w, rh / h, left, top)


def restore_boxes(pred, transform, shape):
    """Map xyxy from the padded model input to original image pixels."""
    sx, sy, left, top = transform
    h, w = shape
    pred = pred.copy()
    pred[:, [0, 2]] = (pred[:, [0, 2]] - left) / sx
    pred[:, [1, 3]] = (pred[:, [1, 3]] - top) / sy
    pred[:, [0, 2]] = pred[:, [0, 2]].clip(0, w)
    pred[:, [1, 3]] = pred[:, [1, 3]].clip(0, h)
    return pred


def load_model(path, base_weights, device):
    # This is the user's trusted custom training checkpoint, not a standard YOLO .pt.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('model'), dict):
        raise ValueError('Expected the custom Temporal7 training checkpoint with model state_dict and args.')
    config = dict(checkpoint.get('args', {}))
    weights = base_weights or config.get('weights', 'yolo26m.pt')
    # Resolve a saved relative backbone filename next to the checkpoint if present.
    if not Path(weights).is_file() and (path.parent / Path(weights).name).is_file():
        weights = str(path.parent / Path(weights).name)
    size = int(config.get('imgsz', 640))
    if size <= 0 or size % 32:
        raise ValueError(f'Invalid checkpoint input size: {size}')
    if int(config.get('frames', 7)) != 7:
        raise ValueError('Checkpoint does not specify seven frames.')
    model = TemporalYOLO(weights, int(config.get('hidden', 32)),
                         bool(config.get('unfreeze_backbone', False)), device).to(device)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.float().eval()
    del checkpoint
    return model, size, config


def stats(values):
    return dict(mean=float(np.mean(values)), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)), min=float(min(values)), max=float(max(values)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    p.add_argument('--sequence', type=Path, default=DEFAULT_SEQUENCE)
    p.add_argument('--base-weights', default=None, help='Original backbone weights used during training; usually yolo26m.pt')
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--device', default='0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--nms-iou', type=float, default=0.7, help='Matches training validation postprocessing; not ground-truth matching IoU')
    p.add_argument('--max-det', type=int, default=300)
    p.add_argument('--fps', type=float, default=25, help='Video playback FPS, independent of measured processing throughput')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--first-half', action='store_true')
    args = p.parse_args()
    if not args.model.is_file() or not args.sequence.is_dir():
        p.error('Model file and sequence folder must exist. Edit defaults or pass --model and --sequence.')
    if not 0 <= args.conf <= 1 or not 0 < args.nms_iou <= 1:
        p.error('Require conf in [0,1] and nms-iou in (0,1].')
    if args.fps <= 0 or args.warmup < 1 or args.limit < 0 or args.max_det < 1:
        p.error('fps/max-det must be positive, warmup >= 1 and limit >= 0.')
    device = torch.device('cuda:' + args.device if args.device.isdigit() else args.device)
    use_cuda = device.type == 'cuda'
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Activate your CUDA PyTorch environment or use --device cpu.')
    paths = [path for path in args.sequence.iterdir()
             if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
    if not paths or any(not path.stem.isdigit() for path in paths):
        raise ValueError('Expected numbered VisDrone images such as 0000001.jpg.')
    paths.sort(key=lambda path: int(path.stem))
    ids = [int(path.stem) for path in paths]
    if any(b - a != 1 for a, b in zip(ids, ids[1:])):
        raise ValueError('Frame IDs must be consecutive, matching the training dataset.')
    # Keep full sequence as reference context even if only some targets are exported.
    target_count = max(1, len(paths) // 2) if args.first_half else len(paths)
    if args.limit:
        target_count = min(target_count, args.limit)
    output = args.output or args.model.parent / 'Videos' / (args.sequence.name + '_temporal7_detections.mp4')
    if output.suffix.lower() != '.mp4':
        p.error('Output filename must end in .mp4.')
    output.parent.mkdir(parents=True, exist_ok=True)
    model, size, config = load_model(args.model, args.base_weights, device)
    torch.backends.cudnn.benchmark = False

    def sync():
        if use_cuda:
            torch.cuda.synchronize(device)

    @torch.inference_mode()
    def predict(index):
        # No decoded-image or feature cache: all seven inputs are read every call.
        sync()
        started = time.perf_counter()
        images, target, target_transform, shape = [], None, None, None
        for slot, j in enumerate(window_indices(index, len(paths))):
            image = cv2.imread(str(paths[j]))
            if image is None:
                raise RuntimeError(f'Cannot decode {paths[j]}')
            if shape is not None and image.shape[:2] != shape:
                raise ValueError('Image dimensions changed within temporal window.')
            shape = image.shape[:2]
            processed, transform = letterbox(image, size)
            images.append(processed)
            if slot == 3:
                target, target_transform = image, transform
        array = np.stack(images).transpose(0, 3, 1, 2).copy()
        tensor = torch.from_numpy(array).unsqueeze(0).to(device).float() / 255.0
        output_pred = model(tensor)
        predictions = non_max_suppression(output_pred, conf_thres=args.conf,
            iou_thres=args.nms_iou, max_det=args.max_det, nc=1,
            end2end=bool(model.base.end2end))
        if len(predictions) != 1:
            raise RuntimeError('Expected one center-target output for the seven-frame window.')
        boxes = predictions[0].detach().cpu().numpy().copy()
        boxes = restore_boxes(boxes, target_transform, target.shape[:2])
        sync()
        duration_ms = (time.perf_counter() - started) * 1000
        return target, boxes, duration_ms

    print(f'Model: {args.model}\nSequence: {args.sequence.name}', flush=True)
    print(f'Input: seven RGB frames at {size} x {size}; target=center; FP32; device={device}', flush=True)
    print(f'Target frames: {target_count}. Warming up {args.warmup} times ONCE...', flush=True)
    for _ in range(args.warmup):
        frame, boxes, _ms = predict(0)
        del frame, boxes
    sync()
    if use_cuda:
        baseline_memory = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        baseline_memory = None
    writer = None
    timings = []
    csv_path = output.with_name(output.stem + '_detections.csv')
    try:
        with csv_path.open('w', newline='', encoding='utf-8') as handle:
            table = csv.writer(handle)
            table.writerow(['frame', 'image', 'label', 'confidence', 'x1', 'y1', 'x2', 'y2'])
            for index in range(target_count):
                frame, boxes, duration_ms = predict(index)
                timings.append(duration_ms)
                height, width = frame.shape[:2]
                if writer is None:
                    video_shape = height, width
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError(f'Cannot create video: {output}')
                if (height, width) != video_shape:
                    raise ValueError('Target dimensions changed; cannot write consistent video.')
                # Everything below is excluded from frame-processing timing.
                for x1, y1, x2, y2, confidence, _cls in boxes:
                    table.writerow([ids[index], paths[index].name, 'vehicle', float(confidence),
                                    float(x1), float(y1), float(x2), float(y2)])
                    a = (min(width-1, max(0, round(float(x1)))), min(height-1, max(0, round(float(y1)))))
                    b = (min(width-1, max(0, round(float(x2)))), min(height-1, max(0, round(float(y2)))))
                    cv2.rectangle(frame, a, b, (0, 255, 0), 1)
                    cv2.putText(frame, 'vehicle', (a[0], max(15, a[1]-5)),
                                cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1, cv2.LINE_AA)
                cv2.putText(frame, f'{args.sequence.name} | Frame {ids[index]}',
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 1, cv2.LINE_AA)
                writer.write(frame)
                del frame, boxes
                if (index+1) % 25 == 0 or index+1 == target_count:
                    print(f'Processed {index+1}/{target_count} | mean {np.mean(timings):.2f} ms/target', flush=True)
    finally:
        if writer is not None:
            writer.release()
    sync()
    memory = dict(
        allocated_after_warmup_mib=baseline_memory / 2**20 if use_cuda else None,
        peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20 if use_cuda else None,
        peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20 if use_cuda else None,
        scope='PyTorch CUDA allocator for this process; includes resident model tensors and inference tensors; excludes other processes, driver and non-PyTorch allocations.')
    metrics = dict(
        model=str(args.model), sequence=str(args.sequence), target_frames=target_count,
        available_frames=len(paths), input_frames_per_call=7, target_frames_per_call=1,
        imgsz=size, precision='FP32', warmup_predictions_excluded=args.warmup,
        confidence=args.conf, nms_iou=args.nms_iou, max_det=args.max_det,
        temporal_protocol='Centered [t-3..t+3], target index 3; repeat edge image at sequence boundary; no image or feature caching.',
        frame_latency_ms=stats(timings),
        mean_frame_processing_latency_ms=float(np.mean(timings)),
        frame_processing_throughput_fps=1000 * target_count / sum(timings),
        gpu_memory=memory,
        timing_scope='Synchronized wall time: seven image reads/decodes, letterboxing, RGB conversion, stacking, device transfer, temporal model, postprocessing, CPU box copy, coordinate restoration. Excludes warmup, model loading, drawing, video/CSV writing, progress and final files. OS disk cache may be warm.',
        buffering_note='Three future frames required; capture/buffering delay is excluded from processing latency. At source FPS F, interior targets require 3/F seconds of lookahead.',
        environment=dict(python=platform.python_version(), torch=torch.__version__,
            ultralytics=ultralytics.__version__, opencv=cv2.__version__, device=str(device),
            torch_cuda=torch.version.cuda, gpu_name=torch.cuda.get_device_name(device) if use_cuda else None))
    metrics_path = output.with_name(output.stem + '_systems_metrics.json')
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    timing_path = output.with_name(output.stem + '_timing.csv')
    with timing_path.open('w', newline='', encoding='utf-8') as handle:
        table = csv.writer(handle); table.writerow(['frame', 'image', 'frame_processing_ms'])
        table.writerows((ids[i], paths[i].name, ms) for i, ms in enumerate(timings))
    lines = [
        f'- Mean frame-processing latency: {np.mean(timings):.2f} ms/target frame — Read seven images, generate center-frame detections, and copy boxes to CPU.',
        f'- Frame-processing throughput: {metrics["frame_processing_throughput_fps"]:.2f} target frames/second.']
    if use_cuda:
        lines.append(f'- Peak allocated GPU memory: {memory["peak_allocated_mib"]:,.2f} MiB — PyTorch model and inference tensors.')
    else:
        lines.append('- Peak allocated GPU memory: N/A (CPU run).')
    lines.append('- Seven-frame centered windows are recomputed without caching; timing excludes video encoding and future-frame buffering delay.')
    report = output.with_name(output.stem + '_computational_metrics.md')
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n' + '\n'.join(lines))
    print(f'\nVideo: {output}\nDetections: {csv_path}\nMetrics: {metrics_path}\nTiming: {timing_path}\nSlide bullets: {report}')


if __name__ == '__main__':
    main()
