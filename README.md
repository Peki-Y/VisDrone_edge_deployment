# YOLO-Master EsMoE-N — VisDrone 边缘部署

这是一个可复现的垂直领域边缘部署示例，对应
[Tencent/YOLO-Master Issue #51](https://github.com/Tencent/YOLO-Master/issues/51)。

本仓库演示了以下内容：

- 在 VisDrone2019-DET 数据集上微调 EsMoE-N。
- 导出 ONNX opset 17 模型，并进行简化和验证。
- 导出 MNN 模型并执行推理。
- 保持宽高比的 letterbox 预处理。
- 面向 VisDrone 的面积自适应 NMS。
- 在全部 548 张验证图像上评估 PyTorch–ONNX–MNN 的 mAP50-95 一致性。
- 在 Linux x86_64 和 Windows x64 上使用 CMake 进行 ONNX Runtime C++ 推理。
- 提供可复现的基准测试、验证结果和 SHA256 证据。

## 仓库结构

```text
.
├── configs/
│   └── visdrone.yaml            # VisDrone 配置与标签转换
├── scripts/
│   ├── train_visdrone.py        # EsMoE-N 微调入口
│   ├── patch_dense_forward.py   # EsMoE 导出一致性补丁
│   ├── export_models.py         # ONNX 和 MNN 导出
│   └── recalibrate_bn.py        # 可选的 BatchNorm 重新校准
├── python/
│   ├── preprocess.py            # Letterbox 预处理
│   ├── postprocess.py           # 预测解码与面积自适应 NMS
│   ├── eval_consistency.py      # 跨后端 mAP 一致性评估
│   ├── benchmark.py             # 后端基准测试
│   └── nms_sweep.py             # NMS 参数扫描
├── cpp/                         # ONNX Runtime C++ 推理实现
├── results/                     # 训练、验证与基准测试结果
├── requirements.txt
└── README.md
```

## 已测试配置

本项目在 Ubuntu 22.04.5 LTS、Python 3.11 和 NVIDIA RTX 3080 10 GB
环境下完成训练。EsMoE-N 在 VisDrone2019-DET 数据集上训练 120 轮，
输入尺寸为 800 × 800，批大小为 2；数据集包含 6,471 张训练图像、
548 张验证图像和 10 个类别。模型以 ONNX opset 17 导出，并使用
ONNX 1.22.0 和 onnxsim 0.7.1 完成验证。Windows x64 C++ 部署使用
Visual Studio 2022、MSVC 和 ONNX Runtime 1.23.2 进行测试。

## 安装

首先安装上游 YOLO-Master 项目。应根据目标 CUDA 或 CPU 平台安装
对应版本的 PyTorch。

```bash
conda create -n yolo_master python=3.11 -y
conda activate yolo_master

git clone https://github.com/Tencent/YOLO-Master.git
cd YOLO-Master
pip install -e .
```

然后进入本仓库并安装部署依赖：

```bash
pip install -r requirements.txt
```

测试时使用的目录结构如下：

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

如果使用其他数据集位置，请更新 `configs/visdrone.yaml`。

## 训练

请显式指定 EsMoE-N 预训练检查点：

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

训练输出会写入 `runs/train/` 目录。

作为复现参考，本次训练记录的最佳 mAP50-95 为 **0.23947**，对应
mAP50 0.40238、精确率 0.53137、召回率 0.40782。完整训练曲线和
逐轮指标见 `results/training/results.csv`。

## EsMoE 导出一致性

EsMoE 在原生评估时使用稀疏专家路径，而模型导出要求操作可被追踪。
所提供的补丁使导出路径与评估时的路由行为保持一致。

导出前，请将补丁应用到上游 YOLO-Master 工作副本：

```bash
python scripts/patch_dense_forward.py \
  ../YOLO-Master/ultralytics/nn/modules/moe/modules.py
```

该补丁只影响导出时的追踪，不会改变训练流程。

## ONNX 和 MNN 导出

```bash
python scripts/export_models.py \
  --model runs/train/esmoe_n_visdrone/weights/best.pt \
  --imgsz 800 \
  --opset 17
```

导出的文件和 `export_summary.json` 会写入 `exports/`。

报告中的一致性评估使用以下文件：

```text
best.pt
best_onnxsim.onnx
best.mnn
```

大型模型文件不包含在 Git 中，应将其附加到仓库的 Release 中。

## ONNX 验证

| 检查项 | 原始 ONNX | 简化后 ONNX |
|---|---:|---:|
| ONNX 检查器 | 通过（PASS） | 通过（PASS） |
| IR 版本 | 8 | 8 |
| Opset | 17 | 17 |
| 输入 | `[1, 3, 800, 800]` | `[1, 3, 800, 800]` |
| 输出 | `[1, 14, 13125]` | `[1, 14, 13125]` |
| 计算图节点数 | 963 | 699 |
| 初始化器数量 | 319 | 354 |
| 文件大小 | 约 12 MB | 约 12 MB |

原始模型与简化后模型的输出等价性：

| 指标 | 结果 |
|---|---:|
| 最大绝对差值 | 0.0 |
| 平均绝对差值 | 0.0 |
| `allclose(atol=1e-4, rtol=1e-4)` | True |

SHA256：

```text
best.onnx:
6e223c2f47b9dd56081263053b9f0f065fc590e28e6c42b508331bcf7fecfc06

best_onnxsim.onnx:
4c2d4b276cced8f19f96ea443a9d5ab6b1ff3c17e3ec6fb29187bb7b4eaa27f0
```

完整证据保存在 `results/onnx_validation/` 中。

## VisDrone 预处理和 NMS

所有被评估的后端都使用相同的保持宽高比的 letterbox 预处理和
面积自适应 NMS 设置。

| 参数 | 最终值 |
|---|---:|
| 输入尺寸 | 800 |
| 置信度阈值 | 0.25 |
| 小目标置信度阈值 | 0.05 |
| 小目标面积阈值 | 1024 px² |
| IoU 阈值 | 0.45 |
| 最大检测数 | 300 |
| 类别数 | 10 |

NMS 参数扫描的最佳结果：

| conf | small conf | IoU | 精确率 | 召回率 | F1 | mAP50 | mAP50-95 | 检测数 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.05 | 0.45 | 0.3866 | 0.4755 | 0.4265 | 0.4589 | 0.2897 | 56,210 |

完整的扫描结果和可视化内容位于 `results/nms_sweep/`。

## 548 张图像的跨后端一致性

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

最终结果：

| 后端 | mAP50 | mAP50-95 | 相对 PyTorch 的 ΔmAP50-95 | 结果 |
|---|---:|---:|---:|---|
| PyTorch | 0.3095 | 0.189084 | 0 | 通过（PASS） |
| ONNX | 0.3094 | 0.189113 | +0.002909 个百分点 | 通过（PASS） |
| MNN | 0.3095 | 0.189112 | +0.002802 个百分点 | 通过（PASS） |

验收目标为：

```text
absolute ΔmAP50-95 < 0.5 percentage points
```

证据：

- `results/consistency/summary.json`
- `results/consistency/full_metrics.json`
- `results/consistency/run_config.json`
- `results/consistency/eval_consistency_548_onnxsim.log`

一致性测试中的延迟数据不用于后端速度比较，因为 PyTorch 使用 CUDA，
而 ONNX 和 MNN 使用 CPU。

## 受控 CPU 基准测试

ONNX 和 MNN 均使用 4 个 CPU 线程进行测试，其中包含 20 次预热迭代和
200 次正式计时迭代。

| 后端 | 阶段 | 平均值（ms） | P50（ms） | P95（ms） | FPS |
|---|---|---:|---:|---:|---:|
| ONNX | 推理 | 76.070 | 76.044 | 76.847 | 13.146 |
| ONNX | 推理 + NMS | 80.160 | 80.141 | 80.976 | 12.475 |
| MNN | 推理 | 130.445 | 130.427 | 131.647 | 7.666 |
| MNN | 推理 + NMS | 134.119 | 134.105 | 135.227 | 7.456 |

来源：`results/benchmark/benchmark_onnx_mnn_cpu_4threads.json`。

## C++ ONNX Runtime 部署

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

Linux x86_64 的 CMake 编译和单图推理均已通过。保留的结果图像为
`results/final_nms_validation/cpp_final.jpg`。

### Windows x64

PowerShell 配置示例：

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

Windows 验收结果：

| 项目 | 结果 |
|---|---|
| 平台 | Windows x64 |
| 构建系统 | CMake + Visual Studio 2022 + MSVC |
| 推理引擎 | ONNX Runtime 1.23.2 |
| 输入尺寸 | 800 |
| 单图检测数 | 162 |
| 基准测试轮数 | 200 |
| 平均延迟 | 83.009 ms |
| P50 延迟 | 80.206 ms |
| P95 延迟 | 101.994 ms |
| FPS | 12.0 |
| 退出码 | 0 |
| 状态 | 通过（PASS） |

完整的 Windows 构建日志、依赖清单、系统报告和校验和保存在
`results/windows_x64_acceptance/` 中。

## 说明

本仓库包含三种评估方案：

1. `results/training/results.csv` 记录原生训练验证结果。
2. `results/consistency/` 使用共享的跨后端评估器。
3. `results/nms_sweep/` 记录后处理参数扫描结果。

由于它们的评估和后处理设置不同，不应直接比较其绝对 mAP 值。
跨后端验收以相同评估器下各后端之间的差异为依据。

模型文件不提交到 Git。与硬件相关的延迟数据只有在设备、线程数和
计时范围相同的情况下才应进行比较。

## 许可证

本仓库遵循上游 YOLO-Master 的许可证。请参阅 `LICENSE`。

