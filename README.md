# ONNX Runtime NvTensorRTRTX EP 精度与性能测试

本 C++17 项目使用 `E:/ENVs/onnxruntime-1.29.0` 中打包的 `NvTensorRTRTX` 和
`OpenVINOExecutionProvider`，对 `ltdetrv2_seg_m_coco/model.onnx` 进行测试。
本项目不采用标准的 `TensorrtExecutionProvider`。

项目使用 ONNX Runtime 1.26 的动态 EP API：

1. 注册 `onnxruntime_providers_nv_tensorrt_rtx.dll`；
2. 发现 `NvTensorRTRTX` 设备；
3. 使用 `AppendExecutionProvider_V2` 将该设备追加到会话中。

这与旧版 TensorRT EP API 不同。不支持的算子仍可由 ONNX Runtime 的 CPU EP 执行。

## 项目概述

本工程对 `ltdetrv2_seg_m_coco` 实例分割模型执行并比较三种推理后端：

| 后端 | 用途 |
|---|---|
| CPUExecutionProvider | 基准与结果对齐参照 |
| NvTensorRTRTX EP | NVIDIA RTX GPU 加速，支持 FP32 / FP16 |
| OpenVINOExecutionProvider（GPU） | Intel iGPU 加速，当前测试使用 FP16 |

运行会完成预热、计时、检测结果 CSV 导出和叠加可视化图输出。

### 程序流程

```text
图像读取（OpenCV）
  -> Letterbox 到模型输入尺寸并记录缩放/填充
  -> NCHW / RGB / float32 预处理
  -> 按参数注册一个 Execution Provider
  -> 预热推理
  -> 多次计时推理
  -> 后处理（阈值、框映射、掩码还原）
  -> 写出 CSV 与可视化叠加图
```

模型输出统一在后处理阶段解析，因此后端差异可以直接使用导出的 CSV 进行量化比较。

### 参数与后端选择

默认使用 NvTensorRTRTX；通过 `--ep` 指定后端：`rtx`（默认）、`cpu`、`openvino`。

OpenVINO、CPU 与 TensorRT-RTX 是互斥选择。

### 正确性导出与对齐

每次运行均写出检测结果 CSV 与可视化叠加图（提供 `--image` 时）：

```text
<image_dir>/<image_stem>_cpu.csv           # CPU 后端检测 CSV
<image_dir>/<image_stem>_cpu.jpg           # CPU 后端叠加图
<image_dir>/<image_stem>_rtx.csv           # TensorRT-RTX 后端检测 CSV
<image_dir>/<image_stem>_rtx.jpg           # TensorRT-RTX 后端叠加图
<image_dir>/<image_stem>_openvino.csv      # OpenVINO 后端检测 CSV
<image_dir>/<image_stem>_openvino.jpg      # OpenVINO 后端叠加图
```

以 CPU 输出为参照，比较检测数量、类别、框 IoU、置信度绝对误差。可视化叠加图用于检查漏检、误检和掩码位置偏移。

## 构建（Visual Studio 2022）

随附的脚本会在配置和构建之前初始化 Visual Studio x64 环境：

```powershell
.\build_vs2022.bat
```

等价的手动命令：

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

构建后的步骤会将 ONNX Runtime、TensorRT-RTX、OpenVINO（含 Intel GPU plugin）、CUDA 运行时以及 OpenCV 的 DLL 复制到 `build/Release/` 和 `workspace/`。
`workspace/` 包含可执行文件和全部运行时 DLL，可直接从该目录运行。
默认从 `E:/ENVs/onnxruntime-1.29.0/bin` 部署其打包的 TensorRT-RTX 1.6.1 运行时。
OpenVINO 的 provider bridge 位于 ORT 的 `lib`，运行时及 Intel GPU plugin 位于 `bin`；均由
CMake 从同一个 ORT 安装目录复制，不依赖 Python 或独立 OpenVINO 安装。

## 运行

请在 `workspace/` 目录下运行，以便模型路径能正确解析：

```powershell
test_trt_rtx.exe --image ../ltdetrv2_seg_m_coco/000000577932.jpg --warmup 1 --runs 10
```

### 命令语法与所有参数

```text
test_trt_rtx.exe [options]
```

| 参数 | 默认值 | 用法与说明 |
| --- | --- | --- |
| `--model <path>` | `../ltdetrv2_seg_m_coco/model.onnx` | 指定 ONNX 模型。模型需要与程序当前的 LT-DETRv2-seg 输出解码逻辑匹配。 |
| `--image <path>` | 不提供 | 输入图片路径；不提供时使用全零输入，仅适合验证运行链路或基准测试。提供时自动输出检测 CSV 与叠加可视化图。 |
| `--compile-ep-context` | 不编译 | 将 `--model` 编译为 EP context ONNX 并保存到 `cache/model.ctx.onnx`，然后立即运行该 context 模型。仅 `--ep rtx` 可用。 |
| `--ep <name>` | `rtx` | 执行后端：`rtx`（NvTensorRTRTX）、`cpu`（CPUExecutionProvider）、`openvino`（OpenVINO Intel GPU）。 |
| `--warmup <n>` | `1` | 正式计时前的预热次数，允许为 `0`。预热不计入最终平均耗时。 |
| `--runs <n>` | `10` | 正式计时的推理次数，必须大于 `0`；输出平均、P50、P95 和最小耗时。 |
| `--no-cuda-graph` | 不启用 | 关闭 NvTensorRTRTX EP 的 CUDA Graph，用于定位或调试；仅对 RTX EP 有意义。 |
| `--help` / `-h` | 不适用 | 打印程序内置帮助及退出。 |

### 常用命令

CPU FP32 基线：

```powershell
test_trt_rtx.exe --ep cpu --model ../ltdetrv2_seg_m_coco/model.onnx --image ../ltdetrv2_seg_m_coco/000000577932.jpg --warmup 5 --runs 10
```

RTX 推理测试：

```powershell
test_trt_rtx.exe --model ../ltdetrv2_seg_m_coco/model.onnx --image ../ltdetrv2_seg_m_coco/000000577932.jpg --warmup 5 --runs 10
```

OpenVINO Intel iGPU 测试：

```powershell
./test_trt_rtx.exe --ep openvino --image ../ltdetrv2_seg_m_coco/000000577932.jpg --warmup 5 --runs 10
```

保存检测框对比图（标签为 COCO 类别 ID）：

```powershell
test_trt_rtx.exe --ep cpu --image ../ltdetrv2_seg_m_coco/000000577932.jpg
test_trt_rtx.exe --image ../ltdetrv2_seg_m_coco/000000577932.jpg
```

默认情况下，所有得分 >= 0.25 的检测结果都会被绘制。

常用检查：

```powershell
# 仅使用 CPU 的基线推理。
test_trt_rtx.exe --ep cpu --runs 10
```

程序启动时会打印发现的 EP 设备，并明确报告 `NvTensorRTRTX` 是否已启用。
首次运行 TensorRT-RTX 时，由于模型需要编译，速度可能较慢。

## ORT 1.29：CPU、OpenVINO iGPU 与 TensorRT-RTX 对比

以下结果来自 `workspace/` 目录，使用 `E:/ENVs/onnxruntime-1.29.0` 和 `E:/ENVs/opencv-4.12.0` 的部署 DLL。
测试图片为 `000000577932.jpg`，检测阈值为 0.25；CPU 与 OpenVINO 使用 5 次预热 / 10 次计时，
RTX 使用 10 次预热 / 100 次计时。

| 模式 | 平均延迟（ms/次） | 相对 CPU | 检测数 |
| --- | ---: | ---: | ---: |
| CPU FP32 | 3302.364 | 1.00x | 57 |
| OpenVINO iGPU FP16 | 427.576 | 7.72x | 57 |
| TensorRT-RTX FP32 | 32.372 | 102.0x | 57 |

OpenVINO iGPU 使用 `device_type=GPU` + `precision=FP16` 配置，精度由 EP 自动匹配。强制 FP32 反而降低 iGPU 性能（约 642ms）。
RTX 是当前最快后端，比 iGPU 快约 13 倍。

三种模式的可视化和原始导出文件位于 `workspace`：
`<image_stem>_cpu.jpg`、`<image_stem>_openvino.jpg`、`<image_stem>_rtx.jpg` 以及相应 CSV 文件。

## EP context 与运行时缓存

TensorRT-RTX runtime cache 和 EP context model 的路径已内置：

* runtime cache：`cache/rtx_runtime_cache/`（映射为 `nv_runtime_cache_path`）
* EP context model：`cache/model.ctx.onnx`（由 `--compile-ep-context` 生成）

首次部署时执行一次：

```powershell
./test_trt_rtx.exe --compile-ep-context `
  --image ../ltdetrv2_seg_m_coco/000000577932.jpg ` --warmup 1 --runs 1
```

后续进程直接加载 context model：

```powershell
./test_trt_rtx.exe `
  --model cache/model.ctx.onnx `
  --image ../ltdetrv2_seg_m_coco/000000577932.jpg ` --warmup 10 --runs 100
```

本机实测首次 context 编译进程约 48.4 秒，随后加载 context 和 kernel cache 的进程约
1.98 秒。模型、TensorRT-RTX 版本、GPU SKU 或驱动环境变化后应重新生成 context/cache。

## 精度修复

本项目直接使用 `E:/ENVs/onnxruntime-1.29.0` 随附的 TensorRT-RTX 1.6.1 运行时，
其中包含 FP32 矩阵乘累加与反卷积精度修复。构建时只会将 ORT 运行时目录中的 DLL。

使用以下命令运行推理对比；完整的 FP32、TF32 和 FP16 指标见下一节。

```powershell
test_trt_rtx.exe `
  --image ../ltdetrv2_seg_m_coco/000000577932.jpg `
  --warmup 10 --runs 100
```

## FP32、TF32 与 FP16 对比

TensorRT-RTX 是强类型网络：`NvTensorRTRTX` EP 本身没有 `fp16_enable` 或
`bf16_enable` provider option，精度由 EP 根据模型权重类型自动匹配。要测试 FP16，需要使用
`tools/convert_fp16_model.py` 生成权重和中间张量为 FP16、但输入和输出仍为
FP32 的模型，因此同一个 C++ 前后处理和比较程序可以直接使用。

在 RTX 4060 Ti、`000000577932.jpg`、检测阈值 0.25 下的实测结果如下。CPU
使用 5 次预热 / 10 次计时；RTX 使用 10 次预热 / 100 次计时。mask IoU 是对每个
按类别、框 IoU >= 0.5 匹配的实例，在 sigmoid 阈值 0.5 下计算。

| 指标 | CPU FP32 | RTX FP32（禁用 TF32） | RTX FP32 + TF32 | RTX FP16 |
|---|---:|---:|---:|---:|
| 延迟（ms / 次） | 1435.370 | 43.796 | 36.317 | 11.183 |
| 相对 CPU 加速 | 1.0x | 32.77x | 39.52x | 128.35x |
| 检测数 | 57 | 57 | 57 | 56 |
| 与 CPU 匹配的实例 | - | 57 / 57 | 57 / 57 | 56 / 57 |
| 框 IoU（最小 / 平均） | - | 0.999864 / 0.999973 | 0.996401 / 0.999140 | 0.933108 / 0.983976 |
| mask IoU（最小 / 平均） | - | 1.000000 / 1.000000 | 0.980769 / 0.999491 | 0.962264 / 0.996576 |
| 得分绝对误差（最大 / 平均） | - | 0.000106 / 0.000024 | 0.001545 / 0.000409 | 0.055895 / 0.003595 |
| 右侧车辆得分 | 0.940856 | 0.940849 | 0.940853 | 0.940918 |

FP16 少掉的是一个 CPU 得分 0.270502 的低分小目标；右侧车辆在所有可运行模式下
均被保留。对本模型，精度优先时应使用禁用 TF32 的 FP32；吞吐优先且允许低分目标
轻微变化时可选 FP16。

生成 FP16 模型并运行：

```powershell
$toolPython = "C:\Users\15760\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$env:PYTHONPATH = "$PWD\third_party\python_onnx_tools"
& $toolPython .\tools\convert_fp16_model.py `
  .\ltdetrv2_seg_m_coco\model.onnx `
  .\ltdetrv2_seg_m_coco\model_fp16_io_fp32.onnx

test_trt_rtx.exe `
  --model ../ltdetrv2_seg_m_coco/model_fp16_io_fp32.onnx `
  --image ../ltdetrv2_seg_m_coco/000000577932.jpg `
  --warmup 10 --runs 100
```

旧的 ORT 1.25.2 `NvTensorRTRTX` 路径不能运行 BF16 ONNX 图：模型验证会在
`Conv(bfloat16)` 处失败。RTX 4060 Ti 的 TensorRT-RTX runtime 还支持 FP8，但
FP8 需要带 `QuantizeLinear` / `DequantizeLinear` 的 PTQ 或 QAT 模型，不能由本
FP32 ONNX 直接安全转换；FP4 仅适用于 Blackwell，因此不适用于本 GPU。

## 运行注意事项

- 首次 TensorRT-RTX 运行可能包含建图或缓存准备成本，应使用预热后数据判断性能；runtime cache 已内置于 `cache/rtx_runtime_cache/`，有助于稳定重复启动耗时。
- 可通过设置环境变量 `NVIDIA_TF32_OVERRIDE=0` 排查 TF32 路径带来的数值偏差；它不是所有差异的通用修复手段，最终仍应以导出结果对齐指标为准。
- NvTensorRTRTX 启动时可能报告可选 `tensorrt_plugins.dll` 加载告警；若模型能正常完成推理且输出验证通过，该告警不等同于推理失败。生产部署仍应固定完整的驱动、CUDA / TensorRT-RTX 与 ORT 组合，并进行目标模型回归测试。
- OpenVINO iGPU 使用 `device_type=GPU` + `precision=FP16` 配置。强制 FP32 会降低 iGPU 性能（实测约 642ms vs FP16 的 427ms）。
