# YOLO-Master EsMoE-N — VisDrone Edge Deployment

A reproducible vertical-domain edge-deployment example for
[Tencent/YOLO-Master Issue #51](https://github.com/Tencent/YOLO-Master/issues/51).

This repository demonstrates:

- EsMoE-N fine-tuning on VisDrone2019-DET.
- ONNX opset 17 export, simplification and validation.
- MNN model export and inference.
- Aspect-ratio-preserving letterbox preprocessing.
- VisDrone-oriented area-adaptive NMS.
- PyTorch–ONNX–MNN mAP50-95 consistency evaluation on all 548 validation images.
- ONNX Runtime C++ inference with CMake on Linux x86_64 and Windows x64.
- Reproducible benchmark, validation and SHA256 evidence.

## Validation status

| Requirement | Status | Evidence |
|---|---|---|
| VisDrone domain fine-tuning | PASS | `results/training/` |
| ONNX checker and simplification | PASS | `results/onnx_validation/` |
| Original vs simplified ONNX equivalence | PASS, maximum absolute difference 0.0 | `results/onnx_validation/original_vs_simplified_output.txt` |
| 548-image cross-backend consistency | PASS | `results/consistency/` |
| Linux x86_64 C++ inference | PASS | `results/final_nms_validation/cpp_final.jpg` |
| Windows x64 C++ build, inference and benchmark | PASS | `results/windows_x64_acceptance/` |

## Repository layout

| Path | Contents |
|---|---|
| `configs/visdrone.yaml` | VisDrone2019-DET configuration and label conversion |
| `scripts/train_visdrone.py` | EsMoE-N fine-tuning entry point |
| `scripts/patch_dense_forward.py` | EsMoE export-consistency patch |
| `scripts/export_models.py` | ONNX and MNN export workflow |
| `scripts/recalibrate_bn.py` | Optional BatchNorm recalibration utility |
| `python/preprocess.py` | Letterbox preprocessing |
| `python/postprocess.py` | Prediction decoding and area-adaptive NMS |
| `python/eval_consistency.py` | 548-image cross-backend mAP evaluation |
| `python/benchmark.py` | Controlled backend benchmark |
| `python/nms_sweep.py` | VisDrone NMS parameter sweep |
| `cpp/` | CMake ONNX Runtime C++ inference |
| `results/` | Training, validation, benchmark and platform evidence |

## Tested configuration

| Item | Value |
|---|---|
| Training operating system | Ubuntu 22.04.5 LTS |
| Python | 3.11 |
| GPU | NVIDIA RTX 3080 10 GB |
| Training epochs | 120 |
| Batch size | 2 |
| Input size | 800 × 800 |
| Dataset | VisDrone2019-DET |
| Training images | 6,471 |
| Validation images | 548 |
| Classes | 10 |
| ONNX opset | 17 |
| ONNX | 1.22.0 |
| ONNX simplifier | onnxsim 0.7.1 |
| Windows compiler | Visual Studio 2022 / MSVC |
| Windows ONNX Runtime | 1.23.2 |

## Installation

Install the upstream YOLO-Master project first. PyTorch should be installed for
the target CUDA or CPU platform.

```bash
conda create -n yolo_master python=3.11 -y
conda activate yolo_master

git clone https://github.com/Tencent/YOLO-Master.git
cd YOLO-Master
pip install -e .
```

Then enter this repository and install the deployment dependencies:

```bash
pip install -r requirements.txt
```

The tested directory layout is:

```text
workspace/
├── YOLO-Master/
├── YOLO-Master-EsMoE-VisDrone-Edge-Public/
└── datasets/
    └── VisDrone/
        ├── images/
        │   ├── train/
        │   └── val/
        └── labels/
            ├── train/
            └── val/
```

Update `configs/visdrone.yaml` when using another dataset location.

## Training

Provide the EsMoE-N pretrained checkpoint explicitly:

```bash
python scripts/train_visdrone.py \
  --model /path/to/YOLO-Master-EsMoE-N.pt \
  --data configs/visdrone.yaml \
  --epochs 120 \
  --imgsz 800 \
  --batch 2 \
  --device 0 \
  --workers 4
```

Training outputs are written under `runs/train/`.

### Recorded training results

The maximum mAP50-95 row in the 120-epoch training log occurred at epoch 101.

| Training row | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Best recorded, epoch 101 | 0.53137 | 0.40782 | 0.40238 | 0.23947 |
| Final, epoch 120 | 0.52728 | 0.40372 | 0.39481 | 0.23397 |

Source: `results/training/results.csv`.

## EsMoE export consistency

EsMoE uses a sparse expert path during native evaluation, while model export
requires traceable tensor operations. The provided patch aligns the export path
with the evaluated routing behavior.

Apply it to the upstream YOLO-Master checkout before exporting:

```bash
python scripts/patch_dense_forward.py \
  ../YOLO-Master/ultralytics/nn/modules/moe/modules.py
```

The patch affects export-time tracing and does not change the training procedure.

## ONNX and MNN export

```bash
python scripts/export_models.py \
  --model runs/train/esmoe_n_visdrone/weights/best.pt \
  --imgsz 800 \
  --opset 17
```

Exported artifacts and `export_summary.json` are written to `exports/`.

The reported consistency evaluation uses:

```text
best.pt
best_onnxsim.onnx
best.mnn
```

Large model files are excluded from Git and should be attached to the repository
release.

## ONNX validation

| Check | Original ONNX | Simplified ONNX |
|---|---:|---:|
| ONNX checker | PASS | PASS |
| IR version | 8 | 8 |
| Opset | 17 | 17 |
| Input | `[1, 3, 800, 800]` | `[1, 3, 800, 800]` |
| Output | `[1, 14, 13125]` | `[1, 14, 13125]` |
| Graph nodes | 963 | 699 |
| Initializers | 319 | 354 |
| File size | approximately 12 MB | approximately 12 MB |

Original-versus-simplified output equivalence:

| Metric | Result |
|---|---:|
| Maximum absolute difference | 0.0 |
| Mean absolute difference | 0.0 |
| `allclose(atol=1e-4, rtol=1e-4)` | True |

SHA256:

```text
best.onnx:
6e223c2f47b9dd56081263053b9f0f065fc590e28e6c42b508331bcf7fecfc06

best_onnxsim.onnx:
4c2d4b276cced8f19f96ea443a9d5ab6b1ff3c17e3ec6fb29187bb7b4eaa27f0
```

Complete evidence is stored in `results/onnx_validation/`.

## VisDrone preprocessing and NMS

All evaluated backends use the same aspect-ratio-preserving letterbox
preprocessing and area-adaptive NMS settings.

| Parameter | Final value |
|---|---:|
| Input size | 800 |
| Confidence threshold | 0.25 |
| Small-object confidence threshold | 0.05 |
| Small-object area threshold | 1024 px² |
| IoU threshold | 0.45 |
| Maximum detections | 300 |
| Classes | 10 |

Best NMS sweep result:

| conf | small conf | IoU | Precision | Recall | F1 | mAP50 | mAP50-95 | Detections |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.05 | 0.45 | 0.3866 | 0.4755 | 0.4265 | 0.4589 | 0.2897 | 56,210 |

Complete sweep results and visualizations are in `results/nms_sweep/`.

## 548-image cross-backend consistency

```bash
python python/eval_consistency.py \
  --pytorch /path/to/best.pt \
  --onnx /path/to/best_onnxsim.onnx \
  --mnn /path/to/best.mnn \
  --val-images ../datasets/VisDrone/images/val \
  --val-labels ../datasets/VisDrone/labels/val \
  --imgsz 800 \
  --num-classes 10 \
  --device cuda:0 \
  --conf 0.25 \
  --small-conf 0.05 \
  --out results/consistency
```

Final results:

| Backend | mAP50 | mAP50-95 | ΔmAP50-95 vs PyTorch | Result |
|---|---:|---:|---:|---|
| PyTorch | 0.3095 | 0.189084 | 0 | PASS |
| ONNX | 0.3094 | 0.189113 | +0.002909 percentage points | PASS |
| MNN | 0.3095 | 0.189112 | +0.002802 percentage points | PASS |

The acceptance target is:

```text
absolute ΔmAP50-95 < 0.5 percentage points
```

Evidence:

- `results/consistency/summary.json`
- `results/consistency/full_metrics.json`
- `results/consistency/run_config.json`
- `results/consistency/eval_consistency_548_onnxsim.log`

The consistency-run latency is not used for backend speed comparison because
PyTorch used CUDA while ONNX and MNN used CPU.

## Controlled CPU benchmark

ONNX and MNN were benchmarked with four CPU threads, 20 warmup iterations and
200 measured iterations.

| Backend | Stage | Mean (ms) | P50 (ms) | P95 (ms) | FPS |
|---|---|---:|---:|---:|---:|
| ONNX | Inference | 76.070 | 76.044 | 76.847 | 13.146 |
| ONNX | Inference + NMS | 80.160 | 80.141 | 80.976 | 12.475 |
| MNN | Inference | 130.445 | 130.427 | 131.647 | 7.666 |
| MNN | Inference + NMS | 134.119 | 134.105 | 135.227 | 7.456 |

Source: `results/benchmark/benchmark_onnx_mnn_cpu_4threads.json`.

## C++ ONNX Runtime deployment

### Linux x86_64

```bash
cd cpp
bash scripts/setup_ort.sh

cmake -S . -B build \
  -DONNXRUNTIME_ROOT_DIR="$(pwd)/third_party/onnxruntime"

cmake --build build -j

./build/yolo_edge \
  ../exports/best_onnxsim.onnx \
  /path/to/image.jpg \
  --nc 10 \
  --bench 200
```

Linux x86_64 CMake compilation and single-image inference passed. The retained
result image is `results/final_nms_validation/cpp_final.jpg`.

### Windows x64

Example PowerShell configuration:

```powershell
$PackageRoot = "D:\path\to\deployment-package"
$CppRoot = Join-Path $PackageRoot "edge\cpp"
$BuildRoot = Join-Path $CppRoot "build-windows-vs2022"

cmake -S $CppRoot -B $BuildRoot `
  -G "Visual Studio 17 2022" `
  -A x64 `
  -DCMAKE_TOOLCHAIN_FILE="D:\tools\vcpkg\scripts\buildsystems\vcpkg.cmake" `
  -DONNXRUNTIME_ROOT_DIR="D:\tools\onnxruntime-win-x64-1.23.2"

cmake --build $BuildRoot --config Release
```

Windows acceptance results:

| Item | Result |
|---|---|
| Platform | Windows x64 |
| Build system | CMake + Visual Studio 2022 + MSVC |
| Inference engine | ONNX Runtime 1.23.2 |
| Input size | 800 |
| Single-image detections | 162 |
| Benchmark rounds | 200 |
| Mean latency | 83.009 ms |
| P50 latency | 80.206 ms |
| P95 latency | 101.994 ms |
| FPS | 12.0 |
| Exit code | 0 |
| Status | PASS |

Complete Windows build logs, dependency inventories, system reports and
checksums are stored in `results/windows_x64_acceptance/`.

## Interpretation notes

This repository contains three evaluation protocols:

1. `results/training/results.csv` records the native training validation.
2. `results/consistency/` uses the shared cross-backend evaluator.
3. `results/nms_sweep/` records the postprocessing parameter sweep.

Their absolute mAP values should not be compared directly because their
evaluation and postprocessing settings differ. Cross-backend acceptance is
based on backend differences under the same evaluator.

Model files are not committed to Git. Hardware-dependent latency should only
be compared under the same device, thread count and timing scope.

## License

This repository follows the upstream YOLO-Master license. See `LICENSE`.
