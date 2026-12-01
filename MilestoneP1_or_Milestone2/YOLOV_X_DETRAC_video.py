""" James Zhan YOLOV-X Output Video Detections """
from pathlib import Path
from types import SimpleNamespace
from collections import deque
import sys
import time
import re
import shutil
import subprocess
import argparse
import numpy as np
import cv2

REPO_DIR = Path(r"C:\Users\zhanj\YOLOV")
SEQUENCE_DIR = Path(r"C:\Users\zhanj\Single-Frame-vs-Multi-Frame-Object-Detection\MilestoneP1_or_Milestone2\VisDrone2019-VID-test-dev\sequences\uav0000201_00000_v")
MODEL_WEIGHTS = REPO_DIR / "weights" / "yolov_x.pth"
OUTPUT_VIDEO = SEQUENCE_DIR.parent.parent / "YOLOV_X_Videos" / "MVI_40855_first_half_detections.mp4"
CONFIDENCE = 0.25
IMAGE_SIZE = 640
OUTPUT_FPS = 25
WINDOW_FRAMES = 5
FIRST_HALF_ONLY = True
FP16 = False 

class YOLOVAdapter:
    """Original YOLOV-X only; never falls back to the single-frame output."""
    def __init__(self, args):
        import torch
        import os
        if not args.repo.is_dir():
            raise FileNotFoundError(f'YOLOV repository not found: {args.repo}')
        self.args = args
        self.torch = torch
        sys.path.insert(0, str(args.repo.resolve()))
        from yolox.exp import get_exp
        from yolox.data.data_augment import ValTransform
        from yolox.data.datasets.vid_classes import VID_classes
        self.names = dict(enumerate(VID_classes))
        device = args.device if args.device is not None else ('cuda:0' if torch.cuda.is_available() else 'cpu')
        if str(device).isdigit():
            device = 'cuda:' + str(device)
        self.device = torch.device(device)
        if args.fp16 and self.device.type != 'cuda':
            raise ValueError('FP16 requires CUDA; omit --fp16 for CPU.')
        exp_path = Path(args.exp)
        if not exp_path.is_absolute():
            exp_path = args.repo / exp_path
        previous = Path.cwd()
        # Experiment imports in the upstream repo sometimes use relative paths.
        try:
            os.chdir(args.repo)
            exp = get_exp(str(exp_path.resolve()), None)
            exp.test_size = (args.imgsz, args.imgsz)
            exp.test_conf = args.ap_conf
            self.network = exp.get_model()
        finally:
            os.chdir(previous)
        checkpoint = torch.load(args.model, map_location='cpu', weights_only=False)
        self.network.load_state_dict(checkpoint['model'], strict=True)
        del checkpoint
        self.network.to(self.device).eval()
        if args.fp16:
            self.network.half()
        self.dtype = torch.float16 if args.fp16 else torch.float32
        self.preprocess = ValTransform(legacy=False)
        self.predictor = SimpleNamespace(device=self.device, model=SimpleNamespace(fp16=args.fp16))

    def sync(self):
        if self.device.type == 'cuda':
            self.torch.cuda.synchronize(self.device)

    def predict(self, source, classes, conf, imgsz, max_det, **unused):
        torch = self.torch
        if len(source) != self.args.frames:
            raise ValueError('Temporal window length mismatch')
        height, width = source[-1].shape[:2]
        if any(im.shape[:2] != (height, width) for im in source):
            raise ValueError('All reference frames must have the target resolution')
        ratio = min(imgsz / height, imgsz / width)
        processed = [self.preprocess(im, None, (imgsz, imgsz))[0] for im in source]
        batch = torch.from_numpy(np.stack(processed)).to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            self.sync()
            begin = time.perf_counter()
            temporal, original = self.network(batch, lframe=0, gframe=len(source), nms_thresh=self.args.nms)
            self.sync()
            forward_ms = 1000 * (time.perf_counter() - begin)
            if len(temporal) != len(source):
                raise RuntimeError('Unexpected YOLOV output count; expected one result per input frame')
            output = temporal[-1]
            if output is None:
                boxes = torch.empty((0, 4), device=self.device)
                scores = torch.empty((0,), device=self.device)
            else:
                labels = output[:, 6].long()
                scores_all = output[:, 4] * output[:, 5]
                mask = torch.zeros_like(labels, dtype=torch.bool)
                for cid in classes:
                    mask |= labels == cid
                mask &= scores_all >= conf
                output = output[mask]
                scores = scores_all[mask]
                order = torch.argsort(scores, descending=True)[:max_det]
                boxes = output[order, :4].clone() / ratio
                boxes[:, 0::2].clamp_(0, width)
                boxes[:, 1::2].clamp_(0, height)
                scores = scores[order]
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=boxes, conf=scores),
                                orig_shape=(height, width), speed={'inference': forward_ms})]


def numerical_sort_key(path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", path.name)]


"""Save full-sequence YOLOV-X detections as PowerPoint-compatible H.264 MP4.

Run in your installed YOLOV virtual environment.
"""

from pathlib import Path
from types import SimpleNamespace
from collections import deque
import sys
import time
import re
import shutil
import subprocess
import argparse

import numpy as np
import cv2


# ================= EDIT SETTINGS HERE =================

REPO_DIR = Path(r"C:\Users\zhanj\YOLOV")

SEQUENCE_DIR = Path(
    r"C:\Users\zhanj\Single-Frame-vs-Multi-Frame-Object-Detection"
    r"\MilestoneP1_or_Milestone2\VisDrone2019-VID-test-dev"
    r"\sequences\uav0000201_00000_v"
)

MODEL_WEIGHTS = REPO_DIR / "weights" / "yolov_x.pth"

OUTPUT_VIDEO = (
    SEQUENCE_DIR.parent.parent
    / "YOLOV_X_Videos"
    / f"{SEQUENCE_DIR.name}_full_PowerPoint.mp4"
)

CONFIDENCE = 0.25
IMAGE_SIZE = 640

# Lower values produce slower playback.
OUTPUT_FPS = 25

WINDOW_FRAMES = 5
FP16 = False

# Leave None if ffmpeg is available on PATH.
# Otherwise specify its executable, for example:
# FFMPEG_EXE = r"C:\ffmpeg\bin\ffmpeg.exe"
FFMPEG_EXE = None

# ======================================================


def find_ffmpeg(value=None):
    """Find FFmpeg using an explicit path or the system PATH."""
    if value:
        candidate = Path(value).expanduser()
        if candidate.is_file():
            return str(candidate.resolve())

        executable = shutil.which(str(value))
        if executable:
            return executable

        raise FileNotFoundError(f"FFmpeg executable not found: {value}")

    executable = shutil.which("ffmpeg")
    if executable:
        return executable

    raise FileNotFoundError(
        "FFmpeg was not found. Install FFmpeg and add its bin folder "
        "to PATH, or set FFMPEG_EXE to the full ffmpeg.exe path."
    )


class YOLOVAdapter:
    """Original YOLOV-X; uses temporal output for the target frame."""

    def __init__(self, args):
        import torch
        import os

        if not args.repo.is_dir():
            raise FileNotFoundError(
                f"YOLOV repository not found: {args.repo}"
            )

        if not Path(args.model).is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {args.model}"
            )

        self.args = args
        self.torch = torch

        sys.path.insert(0, str(args.repo.resolve()))

        from yolox.exp import get_exp
        from yolox.data.data_augment import ValTransform
        from yolox.data.datasets.vid_classes import VID_classes

        self.names = dict(enumerate(VID_classes))

        device = args.device
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        if str(device).isdigit():
            device = "cuda:" + str(device)

        self.device = torch.device(device)

        if args.fp16 and self.device.type != "cuda":
            raise ValueError("FP16 requires CUDA; omit --fp16 for CPU.")

        exp_path = Path(args.exp)
        if not exp_path.is_absolute():
            exp_path = args.repo / exp_path

        previous = Path.cwd()

        try:
            os.chdir(args.repo)
            exp = get_exp(str(exp_path.resolve()), None)
            exp.test_size = (args.imgsz, args.imgsz)
            exp.test_conf = args.ap_conf
            self.network = exp.get_model()
        finally:
            os.chdir(previous)

        checkpoint = torch.load(
            args.model,
            map_location="cpu",
            weights_only=False,
        )

        self.network.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint

        self.network.to(self.device).eval()

        if args.fp16:
            self.network.half()

        self.dtype = torch.float16 if args.fp16 else torch.float32
        self.preprocess = ValTransform(legacy=False)

    def sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def predict(self, source, classes, conf, imgsz, max_det):
        torch = self.torch

        if len(source) != self.args.frames:
            raise ValueError("Temporal window length mismatch.")

        height, width = source[-1].shape[:2]

        if any(im.shape[:2] != (height, width) for im in source):
            raise ValueError(
                "All reference frames must have the target resolution."
            )

        ratio = min(imgsz / height, imgsz / width)

        processed = [
            self.preprocess(im, None, (imgsz, imgsz))[0]
            for im in source
        ]

        batch = torch.from_numpy(np.stack(processed)).to(
            device=self.device,
            dtype=self.dtype,
        )

        with torch.no_grad():
            self.sync()
            begin = time.perf_counter()

            temporal, original = self.network(
                batch,
                lframe=0,
                gframe=len(source),
                nms_thresh=self.args.nms,
            )

            self.sync()
            forward_ms = 1000 * (time.perf_counter() - begin)

            if len(temporal) != len(source):
                raise RuntimeError(
                    "Unexpected YOLOV output count; expected one result "
                    "per input frame."
                )

            output = temporal[-1]

            if output is None:
                boxes = torch.empty((0, 4), device=self.device)
                scores = torch.empty((0,), device=self.device)
            else:
                labels = output[:, 6].long()
                scores_all = output[:, 4] * output[:, 5]

                mask = torch.zeros_like(labels, dtype=torch.bool)

                for class_id in classes:
                    mask |= labels == class_id

                mask &= scores_all >= conf

                output = output[mask]
                scores = scores_all[mask]

                order = torch.argsort(
                    scores,
                    descending=True,
                )[:max_det]

                boxes = output[order, :4].clone() / ratio
                boxes[:, 0::2].clamp_(0, width)
                boxes[:, 1::2].clamp_(0, height)
                scores = scores[order]

        return SimpleNamespace(
            boxes=SimpleNamespace(xyxy=boxes, conf=scores),
            orig_shape=(height, width),
            speed={"inference": forward_ms},
        )


def numerical_sort_key(path):
    """Sort image filenames numerically."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def convert_for_powerpoint(ffmpeg, source, destination):
    """Encode H.264 with yuv420p and even dimensions inside an MP4."""
    print("Converting to H.264 MP4 for PowerPoint...", flush=True)

    # Encode to a temporary output before replacing the final file.
    temporary = destination.with_name(
        destination.stem + "_encoding.mp4"
    )

    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(source),
        "-an",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-movflags", "+faststart",
        str(temporary),
    ]

    conversion = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    if conversion.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            "H.264 conversion failed.\n"
            f"{conversion.stderr}\n"
            f"The intermediate video is retained at:\n{source}"
        )

    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise RuntimeError(
            "FFmpeg did not create a valid output file.\n"
            f"The intermediate video is retained at:\n{source}"
        )

    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--sequence",
        type=Path,
        default=SEQUENCE_DIR,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Default: sequence-name full PowerPoint MP4.",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=REPO_DIR,
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_WEIGHTS,
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=OUTPUT_FPS,
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=WINDOW_FRAMES,
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=CONFIDENCE,
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=IMAGE_SIZE,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional target-frame limit; 0 processes the full sequence.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Accepted for compatibility; full sequence is already default.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=FP16,
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--ffmpeg", default=FFMPEG_EXE)

    options = parser.parse_args()

    if (
        options.frames < 2
        or options.fps <= 0
        or options.limit < 0
        or options.imgsz <= 0
        or not 0.001 <= options.confidence <= 1
    ):
        parser.error(
            "frames must be >=2, fps and imgsz positive, limit "
            "nonnegative, and confidence between 0.001 and 1."
        )

    if not options.sequence.is_dir():
        raise FileNotFoundError(
            f"Sequence folder not found:\n{options.sequence}"
        )

    # Check before inference so a missing FFmpeg installation is caught early.
    ffmpeg = find_ffmpeg(options.ffmpeg)

    paths = sorted(
        [
            path
            for path in options.sequence.iterdir()
            if path.is_file()
            and path.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".bmp"
            }
        ],
        key=numerical_sort_key,
    )

    if not paths:
        raise RuntimeError(
            f"No sequence images found:\n{options.sequence}"
        )

    available = len(paths)

    # No first-half slicing: process every frame by default.
    if options.limit:
        paths = paths[:options.limit]

    if options.output is not None:
        output = options.output.resolve()
    elif options.sequence == SEQUENCE_DIR:
        output = OUTPUT_VIDEO.resolve()
    else:
        output = (
            options.sequence.parent.parent
            / "YOLOV_X_Videos"
            / f"{options.sequence.name}_full_PowerPoint.mp4"
        ).resolve()

    if output.suffix.lower() != ".mp4":
        parser.error("--output must have an .mp4 extension.")

    args = SimpleNamespace(
        repo=options.repo.resolve(),
        exp="exps/yolov/yolov_x.py",
        model=str(options.model.resolve()),
        device=options.device,
        frames=options.frames,
        fp16=options.fp16,
        imgsz=options.imgsz,
        ap_conf=0.001,
        nms=0.5,
    )

    model = YOLOVAdapter(args)

    vehicle_ids = [
        class_id
        for class_id, name in model.names.items()
        if name.lower() in {"car", "bus"}
    ]

    if not vehicle_ids:
        raise RuntimeError(
            "No car or bus classes found in this checkpoint."
        )

    print(
        "YOLOV-X classes: car + bus -> vehicle. "
        "This checkpoint has no separate van/truck classes.",
        flush=True,
    )
    print(
        f"Available images: {available}; "
        f"target frames: {len(paths)}; "
        f"window: {options.frames}",
        flush=True,
    )
    print(
        f"Device: {model.device}; "
        f"precision: {'FP16' if options.fp16 else 'FP32'}",
        flush=True,
    )
    print(f"Output: {output}", flush=True)

    first = cv2.imread(str(paths[0]))

    if first is None:
        raise RuntimeError(f"Cannot decode {paths[0]}")

    height, width = first.shape[:2]
    del first

    output.parent.mkdir(parents=True, exist_ok=True)

    raw_output = output.with_name(
        output.stem + "_mp4v_intermediate.mp4"
    )

    writer = cv2.VideoWriter(
        str(raw_output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        options.fps,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"Cannot open video writer:\n{raw_output}"
        )

    window = deque(maxlen=options.frames)
    written = 0

    try:
        for index, path in enumerate(paths, start=1):
            image = cv2.imread(str(path))

            if image is None:
                raise RuntimeError(f"Cannot decode {path}")

            if image.shape[:2] != (height, width):
                raise ValueError(
                    f"Frame dimensions changed at {path}"
                )

            # Repeat the first frame to initialize the causal window.
            if not window:
                window.extend([image] * options.frames)
            else:
                window.append(image)

            result = model.predict(
                list(window),
                classes=vehicle_ids,
                conf=options.confidence,
                imgsz=options.imgsz,
                max_det=300,
            )

            boxes = result.boxes.xyxy.cpu().numpy()

            # Preserve clean images in the temporal reference window.
            annotated = image.copy()

            for box in boxes:
                x1, y1, x2, y2 = map(int, box)

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    1,
                )

                cv2.putText(
                    annotated,
                    "vehicle",
                    (max(0, x1), max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

            cv2.putText(
                annotated,
                f"YOLOV-X | {options.sequence.name} | "
                f"Frame {index}/{len(paths)}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

            writer.write(annotated)
            written += 1
            del result

            if (
                index == 1
                or index % 25 == 0
                or index == len(paths)
            ):
                print(
                    f"Processed {index}/{len(paths)}",
                    flush=True,
                )

    finally:
        writer.release()

    if written != len(paths):
        raise RuntimeError(
            f"Expected {len(paths)} frames, but wrote {written}."
        )

    convert_for_powerpoint(
        ffmpeg,
        raw_output,
        output,
    )

    print(f"\nSaved PowerPoint-compatible video:\n{output}")
    print(f"Written frames: {written}")
    print(f"Video duration: {written / options.fps:.2f} seconds")
    print(f"Intermediate retained:\n{raw_output}")
    print(
        "Video generation caches raw images; "
        "do not use its runtime as evaluation latency."
    )


if __name__ == "__main__":
    main()