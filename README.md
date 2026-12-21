# trt-toolchain

Takes a PyTorch vision model to an optimized TensorRT engine and measures what each step gains in latency and costs in accuracy. Runs on a laptop RTX 5050 (8 GB) in WSL2 + Docker, as a stand-in for edge GPUs such as Jetson.

```
PyTorch ──► ONNX (verified vs. PyTorch) ──► [INT8: ModelOpt Q/DQ] ──► TensorRT engine ──► latency + mAP
```

## Results: YOLO11n, COCO val2017

| Variant | mAP50-95 | Batch 1 p50 / p99 (ms) | Batch 8 p50 (ms) | Batch 8 FPS |
|---|---|---|---|---|
| PyTorch (TF32 conv) | 0.3882 | 4.87 / 13.48 | 16.12 | 496 |
| TensorRT TF32 | 0.3883 | 2.44 / 4.19 | 10.03 | 796 |
| **TensorRT FP16** | **0.3882** | **2.12 / 3.79** | **5.19** | **1,528** |
| TensorRT INT8 | 0.3793 | 2.52 / 3.93 | 9.13 | 874 |

| Speedup (p50) | TensorRT optimization | FP16 | Total |
|---|---|---|---|
| Batch 1 | 2.00× | 1.15× | 2.30× |
| Batch 8 | 1.61× | 1.93× | 3.11× |

- **The bottleneck moves with batch size.** At batch 1 the GPU is underused, so most of the gain comes from TensorRT fusing layers and cutting kernel launches. At batch 8 the GPU is compute-bound and FP16 contributes almost 2×.
- **p99 improves more than p50.** TensorRT alone cuts batch-1 p99 from 13.5 to 4.2 ms by removing per-layer Python dispatch, which matters for frame deadlines.
- **FP16 is free; INT8 is not worth it on this model.** FP16 costs no accuracy. INT8 is slower than FP16 and loses 0.009 mAP (below).

## Why INT8 is slower here

Batch-8 time per kind of work, from `trtexec --dumpProfile` (sum of layer times):

| | FP16 | INT8 | Difference |
|---|---|---|---|
| Convolutions (85) | 3.92 ms | 3.65 ms | −0.26 ms |
| Activations and quantize ops | 2.52 ms | 5.19 ms | +2.68 ms |
| Data movement | 0.38 ms | 1.32 ms | +0.94 ms |

- **INT8 convolutions are only 7% faster than FP16.** YOLO11n's layers are too small (16–256 channels) to keep INT8 tensor cores busy, so even with zero overhead INT8 could gain only about 5%.
- **The quantize work costs more than it saves.** Every quantized layer's activation is scaled, clamped, rounded and cast in a separate kernel, which doubles the cost of the pointwise work.
- **The first layer alone costs about 1.3 ms.** Quantizing the 3-channel input image and running the first convolution in INT8 take 1.77 ms versus 0.46 ms in FP16.

Experiments, each excluding layers from INT8 (batch-8 FP16 reference: 5.0–5.2 ms):

| INT8 variant | mAP50-95 | Batch 8 p50 (ms) |
|---|---|---|
| All layers quantized | 0.3793 | 9.13 |
| No Cast nodes in the graph (`--high-precision fp32`) | 0.3790 | 9.02 |
| First layer kept in FP16 | 0.3786 | 7.87 |
| First layer and detection head kept in FP16 | 0.3845 | 6.72 |

- Keeping the first layer in FP16 saves 1.26 ms, matching the profile.
- The detection head causes most of the accuracy loss: keeping it in FP16 recovers nearly 60% of the lost mAP and removes its quantize overhead too.
- The best INT8 setup is still 34% slower than FP16, so **FP16 is the right deployment choice for YOLO11n**. INT8 should pay off on larger models where convolutions dominate.

Method: 640×640 input, 100 warm-up + 1,000 timed runs, CUDA events, model forward only. PyTorch and TensorRT both use TF32 for convolutions by default, so PyTorch → TensorRT TF32 isolates the engine's effect. mAP is measured on 4,500 val2017 images; the other 500 are held out for INT8 calibration. Square 640×640 input for every backend.

## Usage

Needs WSL2, Docker and the NVIDIA Container Toolkit. Container: `nvcr.io/nvidia/pytorch:26.02-py3` (PyTorch 2.11, CUDA 13.1, TensorRT 10.15).

```bash
docker build -t trt-toolchain:dev .

./run.sh python scripts/split_coco.py                  # 500 calibration / 4,500 evaluation images
./run.sh python scripts/pipeline.py                    # whole pipeline + summary table
```

Or run each step on its own:

```bash
./run.sh python scripts/bench.py                       # PyTorch latency
./run.sh python scripts/eval.py --images data/coco/splits/eval.txt
./run.sh python scripts/export_onnx.py                 # ONNX export + numerical check
./run.sh python scripts/build_engine.py --onnx models/yolo11n.onnx --precision fp16
./run.sh python scripts/bench_trt.py --engine models/yolo11n_fp16.engine --precision fp16
./run.sh python scripts/quantize_int8.py --onnx models/yolo11n.onnx \
    --exclude "/m/model.0/.*" "/m/model.23/.*"         # INT8 with first layer and head in FP16
./run.sh python scripts/build_engine.py --onnx models/yolo11n_int8.onnx --precision int8
```

Profiling an engine:

```bash
./run.sh trtexec --loadEngine=models/yolo11n_int8.engine --shapes=images:8x3x640x640 \
    --dumpProfile --separateProfileRun > results/profile_int8_b8.txt 2>&1
python3 scripts/parse_profile.py results/profile_fp16_b8.txt results/profile_int8_b8.txt
./run.sh python scripts/inspect_engine.py models/yolo11n_fp16.layers.json models/yolo11n_int8.layers.json
```

Results go to `results/*.csv`, and `pipeline.py` writes a comparison table to `results/summary_*.md`. Each export, quantization and build writes a JSON record to `models/`.

## Roadmap

- [x] PyTorch baseline, ONNX export, TensorRT TF32 / FP16
- [x] Single command for the whole pipeline
- [x] INT8 with calibration and per-layer mixed precision
- [ ] INT8 on a larger model (YOLO11s / YOLO11m)
- [ ] A Transformer model (Depth Anything V2 Small)
- [ ] Nsight profiling, GPU pre-processing, CUDA Graphs

Uses [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and [COCO](https://cocodataset.org).
