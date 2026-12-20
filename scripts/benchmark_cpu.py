"""CPU benchmark for trained YOLO detectors on the TomatoEbola pooled test set.

For each model, measures: file size, parameter count, CPU latency per image
(batch 1) and test mAP, in PyTorch and ONNX formats at 640 and 320 px input.

Usage (from the repo root, virtual environment active):
    python scripts/benchmark_cpu.py --weights weights/yolov8n_pooled_s0.pt weights/yolov8s_pooled_s0.pt

Expects test images at data/<FARM>/test/images (FARM = KASAISA, DIKUMARI, KUKARETA).
Writes results/cpu_benchmark.csv and results/cpu_system_info.json.
"""
import argparse
import csv
import glob
import json
import os
import platform
import statistics
from pathlib import Path
from time import perf_counter

import cv2
import psutil
import torch
import ultralytics
import yaml
from ultralytics import YOLO

FARMS = ["KASAISA", "DIKUMARI", "KUKARETA"]


def make_test_yaml(data_dir: Path) -> Path:
    """Write a dataset yaml whose splits all point at the pooled test images.

    Only split='test' is used for evaluation; train/val keys are required by
    Ultralytics, so they point at the same folders but are never trained on.
    """
    test_dirs = [str((data_dir / f / "test" / "images").resolve()) for f in FARMS]
    for d in test_dirs:
        if not os.path.isdir(d):
            raise SystemExit(f"Missing test folder: {d}")
    # Separate list copies: a shared list makes PyYAML write anchors (&id001),
    # which the Ultralytics YAML loader rejects.
    cfg = dict(train=list(test_dirs), val=list(test_dirs), test=list(test_dirs),
               nc=2, names=["healthy", "infected"])
    out = data_dir / "pooled_test_local.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def load_images(data_dir: Path):
    paths = sorted(p for f in FARMS for p in glob.glob(str(data_dir / f / "test" / "images" / "*.jpg")))
    # Decode once up front so timings measure the model pipeline, not disk reads.
    return [cv2.imread(p) for p in paths]


def time_cpu(model, images, imgsz, warmup, reps):
    for img in images[:warmup]:
        model.predict(img, imgsz=imgsz, device="cpu", verbose=False)
    times = []
    for _ in range(reps):
        for img in images:
            t = perf_counter()
            model.predict(img, imgsz=imgsz, device="cpu", verbose=False)
            times.append((perf_counter() - t) * 1000)
    return statistics.median(times), statistics.mean(times), len(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--sizes", nargs="+", type=int, default=[640, 320])
    ap.add_argument("--formats", nargs="+", default=["pytorch", "onnx"])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--reps", type=int, default=2, help="passes over the test images for timing")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_yaml = make_test_yaml(data_dir)
    images = load_images(data_dir)
    print(f"Loaded {len(images)} test images")

    info = dict(
        cpu=platform.processor(),
        machine=platform.machine(),
        os=f"{platform.system()} {platform.release()}",
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(logical=True),
        ram_gb=round(psutil.virtual_memory().total / 1e9, 1),
        torch_threads=torch.get_num_threads(),
        python=platform.python_version(),
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
    )
    (out_dir / "cpu_system_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))

    rows = []
    csv_path = out_dir / "cpu_benchmark.csv"
    for w in args.weights:
        w = Path(w)
        params = sum(p.numel() for p in YOLO(str(w)).model.parameters())
        for imgsz in args.sizes:
            for fmt in args.formats:
                if fmt == "pytorch":
                    model_path = w
                else:
                    exported = YOLO(str(w)).export(format="onnx", imgsz=imgsz, device="cpu")
                    model_path = w.with_name(f"{w.stem}_{imgsz}.onnx")
                    os.replace(exported, model_path)
                model = YOLO(str(model_path), task="detect")
                med, mean, n = time_cpu(model, images, imgsz, args.warmup, args.reps)
                m = model.val(data=str(test_yaml), split="test", imgsz=imgsz, batch=1,
                              device="cpu", verbose=False, plots=False)
                row = dict(
                    model=w.stem, format=fmt, imgsz=imgsz,
                    file_mb=round(model_path.stat().st_size / 1e6, 1),
                    params_m=round(params / 1e6, 2),
                    latency_median_ms=round(med, 1), latency_mean_ms=round(mean, 1),
                    fps_median=round(1000 / med, 1), timed_images=n,
                    test_mAP50=round(float(m.box.map50), 3),
                    test_mAP50_95=round(float(m.box.map), 3),
                )
                rows.append(row)
                print(row)
                with open(csv_path, "w", newline="") as f:
                    wr = csv.DictWriter(f, fieldnames=list(row.keys()))
                    wr.writeheader()
                    wr.writerows(rows)

    print(f"\nSaved {csv_path}")


if __name__ == "__main__":
    main()