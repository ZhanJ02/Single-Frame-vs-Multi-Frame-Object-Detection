""" Confusion Matrix for YOLOv26m Model """
import argparse
import csv
import json
from pathlib import Path
import time
import re
import platform
import numpy as np

# Edit these paths to match your extracted VisDrone-VID-test-dev folder.
DEFAULT_ROOT = Path(r"C:\Users\zhanj\Single-Frame-vs-Multi-Frame-Object-Detection\MilestoneP1_or_Milestone2\VisDrone2019-VID-test-dev")
DEFAULT_IMAGES = DEFAULT_ROOT / "sequences"
DEFAULT_LABELS = DEFAULT_ROOT / "annotations"
DEFAULT_PREFIX = ""


def iou_matrix(pred, gt):
    pred = np.asarray(pred, dtype=float).reshape(-1, 4)
    gt = np.asarray(gt, dtype=float).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(pred[:, None, 2:], gt[None, :, 2:])
                              - np.maximum(pred[:, None, :2], gt[None, :, :2])).prod(2)
    pa = np.maximum(0, pred[:, 2:] - pred[:, :2]).prod(1)
    ga = np.maximum(0, gt[:, 2:] - gt[:, :2]).prod(1)
    return intersection / np.maximum(pa[:, None] + ga[None, :] - intersection, 1e-12)


def match_counts(boxes, scores, gt, crowds, threshold):
    """Confidence-ordered, one-to-one matching; crowds absorb unmatched detections."""
    boxes = np.asarray(boxes).reshape(-1, 4)
    gt = np.asarray(gt).reshape(-1, 4)
    used = set()
    tp = fp = ignored = 0
    overlaps = iou_matrix(boxes, gt)
    for pi in np.argsort(-np.asarray(scores), kind='stable'):
        available = [j for j in range(len(gt)) if j not in used]
        if available:
            best = max(available, key=lambda j: overlaps[pi, j])
            if overlaps[pi, best] >= threshold:
                used.add(best)
                tp += 1
                continue
        # COCO crowd matching uses intersection / detection area.
        absorbed = False
        for crowd in crowds:
            intersection = np.maximum(0, np.minimum(boxes[pi, 2:], crowd[2:])
                                      - np.maximum(boxes[pi, :2], crowd[:2])).prod()
            area = np.maximum(0, boxes[pi, 2:] - boxes[pi, :2]).prod()
            if intersection / max(area, 1e-12) >= threshold:
                absorbed = True
                break
        if absorbed:
            ignored += 1
        else:
            fp += 1
    return tp, fp, len(gt) - len(used), ignored


def load_samples(images_root, annotations_root, prefix, limit=0):
    """Read original 10-column VisDrone VID annotations, preserving frame order.

    Vehicle IDs: car=4, van=5, truck=6, bus=9. Category 0/11 and
    score=0 rows are ignored regions. Other valid categories are excluded.
    This is a merged-class diagnostic, not the official VisDrone evaluator.
    """
    samples, sequences = [], []
    for folder in sorted(images_root.iterdir()):
        if not folder.is_dir() or not folder.name.startswith(prefix):
            continue
        annotation = annotations_root / (folder.name + '.txt')
        if not annotation.is_file():
            raise FileNotFoundError(f'Missing annotation: {annotation}')
        rows = np.loadtxt(annotation, delimiter=',', ndmin=2) if annotation.stat().st_size else np.empty((0, 10))
        if rows.shape[1] != 10 or not np.isfinite(rows).all():
            raise ValueError(f'{annotation}: expected finite 10-column VID rows')
        grouped = {}
        for row in rows:
            frame, target, x, y, w, h, score, category, truncation, occlusion = row
            if frame < 1 or frame != int(frame) or category != int(category) or w <= 0 or h <= 0:
                raise ValueError(f'{annotation}: invalid frame, category or box')
            ignored = score == 0 or int(category) in {0, 11}
            if ignored or int(category) in {4, 5, 6, 9}:
                # VisDrone left/top are retained directly as pixel coordinates.
                grouped.setdefault(int(frame), []).append(([x, y, x+w, y+h], ignored))
        frame_paths = {}
        for path in folder.iterdir():
            if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}:
                match = re.search(r'(\d+)$', path.stem)
                if match:
                    frame = int(match.group(1))
                    if frame in frame_paths:
                        raise ValueError(f'Duplicate frame: {folder}/{frame}')
                    frame_paths[frame] = path
        if not frame_paths:
            raise ValueError(f'No frames in {folder}')
        missing = set(rows[:, 0].astype(int)) - frame_paths.keys()
        if missing:
            raise FileNotFoundError(f'{folder}: missing annotated frames {sorted(missing)[:10]}')
        sequences.append(folder.name)
        # Include frames with no vehicles: predictions on those frames are FPs.
        for frame, path in sorted(frame_paths.items()):
            samples.append((path, grouped.get(frame, [])))
            if limit and len(samples) >= limit:
                return samples, sequences
    if not samples:
        raise ValueError('No sequence frames found. Point --images to sequences, not the split root.')
    return samples, sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, default=DEFAULT_IMAGES)
    parser.add_argument('--labels', type=Path, default=DEFAULT_LABELS)
    parser.add_argument('--split', default='test', help='Metadata only; paths choose actual split')
    parser.add_argument('--prefix', default=DEFAULT_PREFIX, help='Optional sequence-name prefix')
    parser.add_argument('--check-data', action='store_true', help='Check VID annotation/image matching without inference')
    parser.add_argument('--model', default='yolo26m.pt')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'YOLO26m_VisDrone_Test_Results')
    parser.add_argument('--device', default=None, help='0 for first CUDA GPU, or cpu')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--sweep', default='0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50,0.60,0.70,0.80,0.90', help='Confidence grid; best test F1 is diagnostic, not an unbiased test score')
    parser.add_argument('--conf', type=float, default=0.25, help='Fixed threshold for F1/matrix')
    parser.add_argument('--ap-conf', type=float, default=0.001, help='Low prediction cutoff for AP')
    parser.add_argument('--match-iou', type=float, default=0.5)
    parser.add_argument('--max-det', type=int, default=300)
    parser.add_argument('--limit', type=int, default=0, help='Smoke test only; 0 means all labeled frames')
    parser.add_argument('--warmup', type=int, default=10, help='Untimed warm-up predictions before evaluation')
    args = parser.parse_args()
    if not args.images.is_dir() or not args.labels.exists():
        parser.error('Images directory and annotation path must exist.')
    if not (0 <= args.ap_conf <= args.conf <= 1 and 0 < args.match_iou <= 1):
        parser.error('Require 0 <= ap-conf <= conf <= 1 and 0 < match-iou <= 1.')
    if args.warmup < 1:
        parser.error('warmup must be at least 1 to initialize the backend before timing.')
    if args.limit < 0 or args.max_det < 10:
        parser.error('limit must be nonnegative and max-det must be at least 10.')
    samples, sequences = load_samples(args.images, args.labels, args.prefix, args.limit)
    print('Sequences:', ', '.join(sequences), flush=True)
    print(f'Frames: {len(samples)}; vehicle boxes: {sum(sum(not ignored for _, ignored in b) for _, b in samples)}', flush=True)
    if args.check_data:
        print('VID annotation/image matching passed. No model inference performed.')
        return
    import torch
    import cv2
    import ultralytics
    from ultralytics import YOLO
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    model = YOLO(args.model)
    vehicle_names = {'car', 'van', 'bus', 'truck'}
    car_ids = [int(k) for k, name in model.names.items() if name.lower() in vehicle_names]
    if not car_ids:
        raise ValueError('Checkpoint needs car, bus, or truck classes.')
    print('YOLO classes merged into vehicle:', [model.names[k] for k in car_ids], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = {'info': {}, 'images': [], 'annotations': [],
               'categories': [{'id': 1, 'name': 'vehicle'}]}
    detections, per_image = [], []
    thresholds = sorted(set(float(x) for x in args.sweep.split(',')))
    if not thresholds or any(not args.ap_conf <= x <= 1 for x in thresholds):
        parser.error('Sweep thresholds must be between ap-conf and 1.')
    sweep_totals = {c: np.zeros(4, dtype=np.int64) for c in thresholds}
    totals = np.zeros(4, dtype=np.int64)
    speed_ms = []
    prediction_ms, frame_ms, timing_rows = [], [], []
    predict_options = dict(batch=1, classes=car_ids, conf=args.ap_conf,
                           imgsz=args.imgsz, max_det=args.max_det,
                           device=args.device, verbose=False)
    # Initialize/fuse the backend and warm it using real input, without adding
    # warm-up predictions to accuracy metrics or timed frame counts.
    first_image = cv2.imread(str(samples[0][0]))
    if first_image is None:
        raise RuntimeError(f'Cannot decode {samples[0][0]}')
    print(f'Warming up with {args.warmup} predictions...', flush=True)
    for _ in range(args.warmup):
        warm_results = model.predict(source=first_image, **predict_options)
        del warm_results
    del first_image
    actual_device = torch.device(model.predictor.device)
    use_cuda = actual_device.type == 'cuda'
    def synchronize():
        if use_cuda:
            torch.cuda.synchronize(actual_device)
    synchronize()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(actual_device)
        memory_before = torch.cuda.memory_allocated(actual_device)
    else:
        memory_before = None
    start = time.perf_counter()
    count = 0
    for image_id, (path, labels) in enumerate(samples, 1):
        # Full frame latency: disk read/decode + predict + CPU box transfer.
        # Matching/AP/plotting are deliberately outside this measurement.
        synchronize()
        frame_start = time.perf_counter()
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f'Cannot decode {path}')
        synchronize()
        prediction_start = time.perf_counter()
        result = model.predict(source=image, **predict_options)[0]
        synchronize()
        prediction_duration = (time.perf_counter() - prediction_start) * 1000
        boxes = result.boxes.xyxy.cpu().numpy().copy()
        scores = result.boxes.conf.cpu().numpy().copy()
        synchronize()
        frame_duration = (time.perf_counter() - frame_start) * 1000
        prediction_ms.append(prediction_duration)
        frame_ms.append(frame_duration)
        speed_ms.append(float(result.speed['inference']))
        timing_rows.append([str(path), prediction_duration, frame_duration,
                            float(result.speed['inference'])])
        count += 1
        height, width = result.orig_shape
        dataset['images'].append({'id': image_id, 'file_name': str(path),
                                  'height': height, 'width': width})
        gt, crowds = [], []
        for box, crowd in labels:
            x1, y1, x2, y2 = box
            dataset['annotations'].append({'id': len(dataset['annotations']) + 1,
                'image_id': image_id, 'category_id': 1, 'bbox': [x1, y1, x2-x1, y2-y1],
                'area': (x2-x1)*(y2-y1), 'iscrowd': int(crowd)})
            (crowds if crowd else gt).append(box)
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = map(float, box)
            detections.append({'image_id': image_id, 'category_id': 1,
                'bbox': [x1, y1, x2-x1, y2-y1], 'score': float(score)})
        keep = scores >= args.conf
        counts = match_counts(boxes[keep], scores[keep], gt, crowds, args.match_iou)
        for threshold in thresholds:
            selected = scores >= threshold
            sweep_totals[threshold] += match_counts(boxes[selected], scores[selected], gt, crowds, args.match_iou)
        totals += counts
        per_image.append([str(path), *counts])
        del result, image
        if image_id % 100 == 0:
            print(f'Evaluated {image_id}/{len(samples)} frames', flush=True)
    if count != len(samples):
        raise RuntimeError('Prediction count does not match annotated frame count.')
    synchronize()
    elapsed = time.perf_counter() - start
    # Capture before CPU COCO evaluation or plot generation.
    memory = {
        'device': str(actual_device),
        'gpu_name': torch.cuda.get_device_name(actual_device) if use_cuda else None,
        'gpu_total_mib': torch.cuda.get_device_properties(actual_device).total_memory / 2**20 if use_cuda else None,
        'allocated_after_warmup_mib': memory_before / 2**20 if use_cuda else None,
        'peak_allocated_mib': torch.cuda.max_memory_allocated(actual_device) / 2**20 if use_cuda else None,
        'peak_reserved_mib': torch.cuda.max_memory_reserved(actual_device) / 2**20 if use_cuda else None,
        'peak_allocated_above_warmup_mib': (torch.cuda.max_memory_allocated(actual_device) - memory_before) / 2**20 if use_cuda else None,
        'scope': 'PyTorch CUDA allocator for this process, measured after warm-up. Includes resident model tensors; excludes other processes, driver allocations and non-PyTorch CUDA allocations. CPU runs report null.'
    }
    def latency_stats(values):
        return {'mean': float(np.mean(values)), 'median': float(np.median(values)),
                'p95': float(np.percentile(values, 95)), 'min': float(np.min(values)),
                'max': float(np.max(values))}
    systems = {
        'warmup_predictions_excluded': args.warmup, 'timed_frames': count,
        'batch_size': 1, 'imgsz': args.imgsz,
        'backend_forward_ms': latency_stats(speed_ms),
        'predict_call_latency_ms': latency_stats(prediction_ms),
        'frame_latency_ms': latency_stats(frame_ms),
        'backend_forward_equivalent_fps': 1000 / float(np.mean(speed_ms)),
        'predict_call_throughput_fps': 1000 * count / sum(prediction_ms),
        'frame_processing_throughput_fps': 1000 * count / sum(frame_ms),
        'evaluation_loop_throughput_fps': count / elapsed,
        'evaluation_loop_seconds': elapsed,
        'gpu_memory': memory,
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        'torch': torch.__version__, 'ultralytics': ultralytics.__version__,
                        'opencv': cv2.__version__, 'torch_cuda': torch.version.cuda,
                        'backend_fp16': bool(getattr(model.predictor.model, 'fp16', False))},
        'measurement_notes': {
            'backend_forward': 'Ultralytics-reported model forward only. Equivalent FPS is not end-to-end throughput.',
            'predict_call': 'Synchronized wall time for model.predict, including preprocessing, transfers, forward and postprocessing. Disk read and final CPU box copy excluded.',
            'frame': 'Synchronized wall time from disk read/decode through prediction and CPU box copy. Excludes metric matching, AP, output writing and plotting. OS disk cache may be warm.',
            'evaluation_loop': 'Includes frame processing plus Python annotation/matching/collection and progress printing. Excludes warm-up, annotation loading, model loading, final AP and output files.',
            'comparison': 'Serial batch-1 measurement with per-frame synchronization. Use matching hardware, inputs and settings. Temporal capture/buffering delay is not measured.'
        }
    }
    (args.output/'systems_metrics.json').write_text(json.dumps(systems, indent=2), encoding='utf-8')
    with (args.output/'per_image_timing.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['image', 'predict_call_ms', 'frame_processing_ms', 'backend_forward_ms'])
        writer.writerows(timing_rows)
    tp, fp, fn, ignored = map(int, totals)
    precision = tp / (tp+fp) if tp+fp else 0.0
    recall = tp / (tp+fn) if tp+fn else 0.0
    f1 = 2*tp / (2*tp+fp+fn) if 2*tp+fp+fn else 0.0
    coco = COCO()
    coco.dataset = dataset
    coco.createIndex()
    if detections:
        evaluator = COCOeval(coco, coco.loadRes(detections), 'bbox')
        evaluator.params.maxDets = [1, 10, args.max_det]
        evaluator.evaluate()
        evaluator.accumulate()
        # Avoid summarize()'s hard-coded maxDets=100 assumption.
        values = evaluator.eval['precision'][:, :, 0, 0, -1]
        valid = values[values >= 0]
        ap = float(valid.mean()) if len(valid) else 0.0
        ap50 = float(values[0][values[0] >= 0].mean())
        ap75 = float(values[5][values[5] >= 0].mean())
        ar = float(evaluator.eval['recall'][:, 0, 0, -1].mean())
        curve = values[0].tolist()
    else:
        ap = ap50 = ap75 = ar = 0.0
        curve = [0.0] * 101
    summary = {'model': args.model, 'split': args.split, 'class': 'vehicle',
        'images': count, 'sequences': sequences, 'prefix': args.prefix,
        'imgsz': args.imgsz, 'dataset': 'VisDrone-VID', 'yolo_classes': [model.names[k] for k in car_ids],
        'coordinates': 'VisDrone left,top,width,height converted to xyxy',
        'ignore_regions_applied': True, 'partial_run': bool(args.limit), 'confidence': args.conf,
        'matching_iou': args.match_iou, 'ap_confidence_floor': args.ap_conf,
        'max_detections_per_image': args.max_det, 'TP': tp, 'FP': fp, 'FN': fn,
        'ignored_crowd_predictions': ignored, 'precision': precision, 'recall': recall,
        'f1': f1, 'AP50': ap50, 'AP75': ap75, 'AP50_95': ap, 'AR50_95': ar,
        'mean_inference_ms': float(np.mean(speed_ms)),
        'pipeline_images_per_second': count / elapsed, 'systems': systems,
        'note': 'GT car/van/truck/bus merged into vehicle; COCO pretrained YOLO has car/bus/truck but no separate van class. Ignore rows absorb unmatched predictions by intersection/detection area at match-iou. COCO-style AP; fixed-threshold F1 uses confidence-ordered matching. '
                'TN/accuracy undefined for object detection. Timing excludes warm-up; see systems_metrics.json for scopes; '
                'not an official VisDrone benchmark score.'}
    sweep_rows = []
    for threshold, values in sweep_totals.items():
        stp, sfp, sfn, signored = map(int, values)
        sweep_rows.append(dict(confidence=threshold, TP=stp, FP=sfp, FN=sfn, ignored=signored,
            precision=stp/max(stp+sfp, 1), recall=stp/max(stp+sfn, 1),
            f1=2*stp/max(2*stp+sfp+sfn, 1)))
    best = max(sweep_rows, key=lambda row: row['f1'])
    summary['best_grid_f1_diagnostic'] = best
    summary['threshold_selection_note'] = 'Maximum over requested confidence grid on this split. Tune on validation and use --conf for unbiased test reporting.'
    with (args.output/'confidence_sweep.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(best))
        writer.writeheader()
        writer.writerows(sweep_rows)
    best_matrix = np.array([[best['TP'], best['FP']], [best['FN'], 0]])
    np.savetxt(args.output/'best_f1_confusion_matrix.csv', best_matrix, fmt='%d', delimiter=',')
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(best_matrix, cmap='Blues')
    for row in range(2):
        for col in range(2):
            ax.text(col, row, 'N/A' if row == col == 1 else str(best_matrix[row, col]), ha='center', va='center')
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Vehicle', 'Background'],
           yticklabels=['Vehicle', 'Background'], xlabel='Ground truth', ylabel='Prediction',
           title=f"Best grid F1={best['f1']:.4f}; conf={best['confidence']}; IoU={args.match_iou}\nDiagnostic threshold selection on {args.split}")
    fig.tight_layout()
    fig.savefig(args.output/'best_f1_confusion_matrix.png', dpi=200)
    plt.close(fig)
    print('BEST CONFIDENCE-GRID RESULT (diagnostic):', best, flush=True)
    (args.output/'metrics.json').write_text(json.dumps(summary, indent=2))
    (args.output/'predictions_coco.json').write_text(json.dumps(detections))
    with (args.output/'per_image.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['image', 'TP', 'FP', 'FN', 'ignored'])
        writer.writerows(per_image)
    # Per-sequence fixed-threshold counts, preserving each sequence's identity.
    sequence_totals = {}
    for row in per_image:
        name = Path(row[0]).parent.name
        sequence_totals.setdefault(name, np.zeros(4, dtype=np.int64))
        sequence_totals[name] += row[1:]
    with (args.output/'per_sequence.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['sequence', 'TP', 'FP', 'FN', 'ignored', 'precision', 'recall', 'f1'])
        for name, counts in sequence_totals.items():
            stp, sfp, sfn, signored = map(int, counts)
            writer.writerow([name, stp, sfp, sfn, signored,
                             stp/(stp+sfp) if stp+sfp else 0,
                             stp/(stp+sfn) if stp+sfn else 0,
                             2*stp/(2*stp+sfp+sfn) if 2*stp+sfp+sfn else 0])
    matrix = np.array([[tp, fp], [fn, 0]])
    np.savetxt(args.output/'confusion_matrix.csv', matrix, fmt='%d', delimiter=',')
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap='Blues')
    for row in range(2):
        for col in range(2):
            ax.text(col, row, 'N/A' if row == col == 1 else str(matrix[row, col]),
                    ha='center', va='center')
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Vehicle', 'Background'],
           yticklabels=['Vehicle', 'Background'], xlabel='Ground truth', ylabel='Prediction',
           title=f'Vehicle detection: conf={args.conf}, IoU={args.match_iou}')
    fig.tight_layout()
    fig.savefig(args.output/'confusion_matrix.png', dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot(np.linspace(0, 1, 101), curve)
    ax.set(xlabel='Recall', ylabel='Interpolated precision', xlim=(0, 1), ylim=(0, 1),
           title=f'Vehicle precision-recall at IoU=0.50 (AP={ap50:.4f})')
    fig.tight_layout()
    fig.savefig(args.output/'precision_recall_curve.png', dpi=200)
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    print(f'Precision {precision:.4f} | Recall {recall:.4f} | F1 {f1:.4f}')
    print('\nSYSTEMS RESULTS (after warm-up)')
    print(f"Predict latency: {systems['predict_call_latency_ms']['mean']:.2f} ms mean, "
          f"{systems['predict_call_latency_ms']['p95']:.2f} ms p95")
    print(f"Frame latency (read to CPU boxes): {systems['frame_latency_ms']['mean']:.2f} ms mean")
    print(f"Frame processing throughput: {systems['frame_processing_throughput_fps']:.2f} frames/sec")
    print(f"Evaluation loop throughput: {systems['evaluation_loop_throughput_fps']:.2f} frames/sec")
    if use_cuda:
        print(f"Peak GPU allocated: {memory['peak_allocated_mib']:.2f} MiB")
        print(f"Peak GPU reserved: {memory['peak_reserved_mib']:.2f} MiB")
    else:
        print('Peak CUDA GPU memory: N/A (CPU/non-CUDA run)')
    print(f'Results saved to {args.output.resolve()}')


if __name__ == '__main__':
    main()
