# Lightweight YOLO detection of tomato leaf miner damage on low-cost CPUs

A small benchmark of how well small YOLOv8 object detectors find *Tuta absoluta* (tomato leaf miner) damage on tomato leaves, how fast they run on an old laptop CPU, and how well they generalise to a farm they were not trained on.

It uses the TomatoEbola dataset (Shehu et al., 2025): 326 images of tomato leaves from three farms in Yobe State, Nigeria, with bounding boxes labelled `healthy` and `infected`.

**Research question:** can a pest-detection model be made small and fast enough to run on cheap hardware without losing much accuracy, and does it still work on a farm it has not seen?

## Key findings

1. **YOLOv8n is the better fit for cheap hardware.** On the pooled data it matched YOLOv8s within run-to-run variation (mAP50 0.535 ± 0.064 vs 0.551 ± 0.017), with 3.5× fewer parameters (3.1M vs 11.1M), and ran 1.8× faster on a laptop CPU (194 ms vs 344 ms per image).
2. **Reducing the input from 640 to 320 px made YOLOv8n about 4× faster on CPU** (194 ms to 49 ms per image, about 20 images per second) for a drop in mAP50 from 0.564 to 0.512.
3. **Exporting YOLOv8n to ONNX made it about 1.6× faster on CPU** (194 ms to 121 ms at 640 px). See the limitations section on ONNX accuracy.
4. **Cross-farm generalisation was uneven.** Trained on two farms, the model held up on Dikumari (mAP50 0.490) and Kukareta (0.475), but dropped to 0.290 on Kasaisa, where infected-leaf AP50 fell to 0.073.
5. **Infected leaves were harder to detect than healthy leaves in every setting**, which matters because infected leaves are the class growers need to find.

## Dataset

- **TomatoEbola**, Zenodo record [13324917](https://zenodo.org/records/13324917). Access is restricted: request it on Zenodo. **The images are not included in this repository.**
- I used the authors' YOLOv8 exports (`*.v1i.yolov8.zip`) and their existing train/valid/test split for each farm, without changes.
- 326 images, 784 boxes (419 healthy, 365 infected), no augmented duplicates.

| Farm | Train | Valid | Test |
|---|---|---|---|
| Kasaisa | 81 | 10 | 10 |
| Dikumari | 98 | 12 | 12 |
| Kukareta | 82 | 11 | 10 |

## Experiments

All models start from COCO-pretrained Ultralytics weights and are trained for 100 epochs at 640 px, batch 16, with SGD (lr0 0.01, momentum 0.937, weight decay 0.0005, 3 warm-up epochs), following the hyperparameters reported in the paper. Each experiment was run with three seeds (0, 1, 2) and `deterministic=True`. Training ran on a Kaggle Tesla T4 GPU.

| Setting | Train on | Test on |
|---|---|---|
| `kasaisa` | Kasaisa train | Kasaisa test (10 images) |
| `pooled` | All three farms' train splits | All three farms' test splits (32 images) |
| `lofo_<farm>` (leave one farm out) | The other two farms' train splits | **All** images of the held-out farm (101 to 122 images) |

## Results

### Accuracy on held-out test images (mean ± standard deviation over 3 seeds)

| Model | Setting | mAP50 | mAP50-95 | Healthy AP50 | Infected AP50 | Train time (min, T4) |
|---|---|---|---|---|---|---|
| YOLOv8n | Kasaisa only | 0.362 ± 0.058 | 0.162 ± 0.036 | 0.549 | 0.176 | 1.6 |
| YOLOv8n | Pooled | 0.535 ± 0.064 | 0.304 ± 0.027 | 0.598 | 0.472 | 3.7 |
| YOLOv8s | Pooled | 0.551 ± 0.017 | 0.309 ± 0.030 | 0.649 | 0.453 | 6.0 |
| YOLOv8n | Leave out Kasaisa | 0.290 ± 0.052 | 0.124 ± 0.030 | 0.506 | 0.073 | 2.8 |
| YOLOv8n | Leave out Dikumari | 0.490 ± 0.013 | 0.275 ± 0.014 | 0.621 | 0.359 | 2.6 |
| YOLOv8n | Leave out Kukareta | 0.475 ± 0.034 | 0.279 ± 0.020 | 0.576 | 0.373 | 2.8 |

Full per-run results: [`results/results_raw.csv`](results/results_raw.csv).

### CPU inference on a low-cost laptop

Pooled seed-0 models, run on an **Intel Core i5-7200U @ 2.50GHz** (2 cores, 4 threads, 2016), 16 GB RAM, Windows 11, PyTorch 2.15.0 (CPU), Ultralytics 8.4.228. Batch size 1. Latency is the median of 64 timed predictions after 10 warm-up runs, and includes pre-processing, inference and post-processing (NMS) but not JPEG decoding. mAP is on the pooled test set (32 images).

| Model | Format | Input | Params (M) | File (MB) | Median latency (ms) | FPS | Test mAP50 | Test mAP50-95 |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n | PyTorch | 640 | 3.14 | 6.5 | 193.9 | 5.2 | 0.564 | 0.316 |
| YOLOv8n | ONNX | 640 | 3.14 | 12.8 | 120.5 | 8.3 | 0.502* | 0.298* |
| YOLOv8n | PyTorch | 320 | 3.14 | 6.5 | 48.8 | 20.5 | 0.512 | 0.291 |
| YOLOv8n | ONNX | 320 | 3.14 | 12.6 | 31.8 | 31.4 | 0.466* | 0.271* |
| YOLOv8s | PyTorch | 640 | 11.14 | 22.5 | 343.6 | 2.9 | 0.534 | 0.276 |
| YOLOv8s | ONNX | 640 | 11.14 | 44.7 | 311.9 | 3.2 | 0.445* | 0.241* |
| YOLOv8s | PyTorch | 320 | 11.14 | 22.5 | 103.0 | 9.7 | 0.460 | 0.254 |
| YOLOv8s | ONNX | 320 | 11.14 | 44.6 | 85.9 | 11.6 | 0.391* | 0.220* |

\* See limitations. ONNX files are larger because Ultralytics stores `.pt` weights at 16-bit precision, while the ONNX export stores 32-bit weights.

Raw output: [`results/cpu_benchmark.csv`](results/cpu_benchmark.csv), [`results/cpu_system_info.json`](results/cpu_system_info.json).

## Comparison with the original paper

The paper reports mAP of 0.67 for YOLOv8n and 0.737 for YOLOv8l on Kasaisa. My YOLOv8n Kasaisa result is lower (mAP50 0.362 ± 0.058). These numbers are **not directly comparable**:

- **Different test images.** My Kasaisa test split has 14 box instances; the paper's Kasaisa results list 28.
- **Unclear metric.** The paper does not say whether its mAP is mAP50 or mAP50-95, so I report both.
- **Very small test sets.** With 10 test images, one image can move mAP noticeably, which is why I report the mean over three seeds.

This repository is therefore a related benchmark on the same dataset, not a replication of the paper.

## Limitations

- **Small data.** Test sets are 10 to 32 images (101 to 122 for leave-one-farm-out), so differences of a few points are within noise.
- **ONNX accuracy.** An FP32 ONNX export should give almost the same accuracy as its PyTorch source, but here it scored 0.06 to 0.09 mAP50 lower. I think this comes from the evaluation pipeline rather than the model: Ultralytics pads PyTorch inputs only as much as needed, while the fixed-size ONNX model pads every image to a full square. **I have not verified this.** Treat the ONNX rows as a speed result only.
- **One CPU.** Speeds are from a single laptop; other hardware (for example a Raspberry Pi) will differ.
- **Kasaisa generalisation.** Kasaisa photos have a much smaller median size than the other farms' (reported in the paper), which may explain the drop on that farm. This is a hypothesis I have not tested.
- **Optimiser note.** A first Kasaisa run with Ultralytics' default `optimizer=auto` (which switched to AdamW, lr 0.0017) scored test mAP50 0.265 (single run). All reported results use SGD to match the paper.
- **Reproducibility.** Re-running all 18 training runs gave identical mAP values to three decimal places on the same GPU and software.

## Reproduce

1. Request access to TomatoEbola on Zenodo and download the three `*.v1i.yolov8.zip` files.
2. **Training (GPU):** upload them as a private Kaggle dataset and run [`notebooks/tomatoebola_experiments.ipynb`](notebooks/tomatoebola_experiments.ipynb) with a T4 GPU.
3. **CPU benchmark:**
   ```powershell
   git clone https://github.com/Edcology/tomatoebola-yolo-efficiency.git
   cd tomatoebola-yolo-efficiency
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install ultralytics onnx onnxruntime onnxslim
   # extract each zip into data\KASAISA, data\DIKUMARI, data\KUKARETA
   python scripts\benchmark_cpu.py --weights weights\yolov8n_pooled_s0.pt weights\yolov8s_pooled_s0.pt
   ```

## Repository layout

```
notebooks/   Kaggle notebook: data checks, configs, all training runs
scripts/     benchmark_cpu.py: CPU latency, size and accuracy benchmark
weights/     Pooled seed-0 YOLOv8n and YOLOv8s weights (best.pt)
results/     results_raw.csv, results_summary.csv, cpu_benchmark.csv, cpu_system_info.json
```

## References

- Shehu, H. A., Ackley, A., Mark, M., Eteng, O. E., Sharif, M. H. and Kusetogullari, H. (2025). YOLO for early detection and management of *Tuta absoluta*-induced tomato leaf diseases. *Frontiers in Plant Science*, 16, 1524630. https://doi.org/10.3389/fpls.2025.1524630
- TomatoEbola dataset (2024). Zenodo. https://zenodo.org/records/13324917 (CC BY 4.0)
- Ultralytics YOLOv8: https://github.com/ultralytics/ultralytics
