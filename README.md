# trt-toolchain

Takes a PyTorch vision model to an optimized TensorRT engine and measures what each step gains in latency and costs in accuracy. Runs on a laptop RTX 5050 (8 GB) in WSL2 + Docker, as a stand-in for edge GPUs such as Jetson.

```
PyTorch ──► ONNX (verified vs. PyTorch) ──► [INT8: ModelOpt Q/DQ] ──► TensorRT engine ──► latency + mAP
```

Covers YOLO11n / s / m (detection) and Depth Anything V2 Small (Transformer), plus GPU pre-processing, CUDA Graphs and Nsight traces of the full frame.

## Results: YOLO11, COCO val2017

| Model | Variant | mAP50-95 | Batch 1 p50 / p99 (ms) | Batch 8 p50 (ms) | Batch 8 FPS |
|---|---|---|---|---|---|
| YOLO11n | PyTorch (TF32 conv) | 0.3882 | 5.15 / 10.32 | 16.02 | 498 |
| | TensorRT TF32 | 0.3883 | 2.34 / 3.16 | 10.05 | 789 |
| | **TensorRT FP16** | **0.3882** | **2.05 / 3.77** | **5.25** | **1,514** |
| | TensorRT INT8 | 0.3772 | 2.58 / 3.85 | 9.14 | 874 |
| | TensorRT INT8 mixed | 0.3834 | 2.13 / 2.85 | 6.70 | 1,190 |
| YOLO11s | PyTorch (TF32 conv) | 0.4614 | 5.44 / 11.10 | 35.40 | 226 |
| | TensorRT TF32 | 0.4614 | 4.19 / 4.43 | 23.42 | 341 |
| | **TensorRT FP16** | **0.4608** | **2.17 / 3.55** | **10.32** | **775** |
| | TensorRT INT8 | 0.4493 | 2.93 / 4.07 | 14.55 | 547 |
| | TensorRT INT8 mixed | 0.4586 | 2.61 / 3.88 | 11.62 | 688 |
| YOLO11m | PyTorch (TF32 conv) | 0.5077 | 11.15 / 17.02 | 87.72 | 91 |
| | TensorRT TF32 | 0.5076 | 8.86 / 9.02 | 61.13 | 130 |
| | **TensorRT FP16** | **0.5075** | **3.81 / 4.48** | **23.98** | **333** |
| | TensorRT INT8 | 0.4946 | 5.42 / 6.00 | 31.54 | 255 |
| | TensorRT INT8 mixed | 0.5055 | 4.83 / 5.60 | 27.56 | 290 |

*INT8 mixed* keeps the first layer and the detection head in FP16.

| FP16 speedup over PyTorch (p50) | YOLO11n | YOLO11s | YOLO11m |
|---|---|---|---|
| Batch 1 | 2.51× | 2.50× | 2.92× |
| Batch 8 | 3.05× | 3.43× | 3.66× |

- **FP16 is the right choice for all three models.** It is 2.5–3.7× faster than PyTorch and changes mAP by at most 0.0006.
- **The bottleneck moves with batch size.** For YOLO11n at batch 1 the GPU is underused, so most of the gain comes from running the network as a TensorRT engine (2.20×) and little from FP16 (1.14×). At batch 8 the GPU is compute-bound and FP16 contributes more (1.92×) than the engine (1.59×).
- **INT8 never beats FP16 here, on any model size.** The best case, YOLO11n mixed at batch 1, is a tie within noise.

## Why INT8 is slower here

Batch-8 time per kind of work, FP16 → INT8 mixed, from `trtexec --dumpProfile` (sum of layer times, so not equal to the latencies above):

| | YOLO11n | YOLO11s | YOLO11m |
|---|---|---|---|
| Convolutions | 4.00 → 2.93 ms | 6.36 → 4.67 ms | 15.26 → 10.46 ms |
| Activations and quantize ops | 2.56 → 3.76 ms | 3.30 → 5.67 ms | 6.57 → 10.50 ms |
| Data movement | 0.39 → 1.08 ms | 0.41 → 1.65 ms | 0.64 → 6.73 ms |
| Other | 0.16 → 0.10 ms | 0.25 → 0.11 ms | 0.27 → 0.13 ms |
| **Total** | **7.11 → 7.87 ms** | **10.31 → 12.10 ms** | **22.74 → 27.82 ms** |

- **The convolutions do get faster**, by 26–31%.
- **The work around them costs more than that saves.** Each quantized activation has to be scaled, clamped, rounded and cast, and data is moved and reshaped between layers.
- **A larger model does not fix it.** I expected INT8 to pay off once convolutions dominate. On YOLO11m they save 4.8 ms, but data movement alone adds 6.1 ms and the pointwise work another 3.9 ms.

Experiments on YOLO11n, each excluding layers from INT8 (batch-8 FP16 reference: 5.2 ms):

| INT8 variant | mAP50-95 | Batch 8 p50 (ms) |
|---|---|---|
| All layers quantized | 0.3772 | 9.14 |
| No Cast nodes in the graph (`--high-precision fp32`) | 0.3776 | 9.02 |
| First layer kept in FP16 | 0.3766 | 7.86 |
| First layer and detection head kept in FP16 | 0.3834 | 6.70 |

- Keeping the first layer in FP16 saves 1.3 ms. Quantizing the 3-channel input image is the slowest single step in the INT8 engine (1.2 ms).
- The detection head causes more than half of the accuracy loss, and keeping it in FP16 also removes its quantize overhead.

**Calibration bug in ModelOpt 0.41.** Its calibration reader repeats the last image N times instead of using N images. `quantize_int8.py` patches this and stops if fewer images reach the calibrator than requested. INT8 results published here before the fix were calibrated on a single image (YOLO11n: 0.3793 mAP, 0.3845 mixed). With 256 distinct images the mAP is about 0.001–0.002 lower and the latency is unchanged.

## Results: Depth Anything V2 Small

A ViT-S encoder with a DPT head, 518×518 input.

| Variant | AbsRel vs. PyTorch FP32 | δ1 vs. PyTorch FP32 | Batch 1 p50 / p99 (ms) | Batch 8 p50 (ms) | Batch 8 FPS |
|---|---|---|---|---|---|
| PyTorch TF32 | 0.0003 | 1.0000 | 22.52 / 23.20 | 166.34 | 48 |
| PyTorch FP16 | 0.0011 | 1.0000 | 8.89 / 12.80 | 66.57 | 121 |
| TensorRT TF32 | 0.0007 | 1.0000 | 18.70 / 18.92 | 154.62 | 52 |
| **TensorRT FP16** | **0.0020** | **0.9999** | **5.16 / 6.00** | **37.65** | **212** |
| TensorRT INT8 | 0.1718 | 0.7317 | 5.04 / 5.21 | 34.84 | 228 |
| TensorRT INT8, linear layers only | 0.0516 | 0.9690 | 4.58 / 4.76 | 32.30 | 247 |

AbsRel and δ1 measure **agreement with the FP32 PyTorch output** on 4,500 COCO images, **not depth accuracy**: COCO has no ground-truth depth.

- **FP16 is the recommended variant**: 4.4× faster than PyTorch TF32 and 1.7–1.8× faster than PyTorch FP16, with an output that stays within 0.2% on average.
- **INT8 can be faster than FP16 here, unlike on YOLO, but the output changes a lot.** Quantizing only the linear layers cuts latency by 11% at batch 1 and 14% at batch 8, for about 26× the deviation. The GPU was at 86 °C in the FP16 batch-8 run and 82 °C in the INT8 one, so part of the batch-8 gap may be thermal.
- **One layer decided that result.** In shorter tests, quantizing the attention output projection (`o_proj`) slowed the attention kernels from about 8 to 11.6 ms and cancelled the gain, so it stays in FP16.
- **The two PyTorch rows differ in more than precision.** PyTorch picks flash attention in FP16 and a different kernel in TF32.

ImageNet normalization is inside the exported graph, so every backend gets the same input. Images are resized to 518 on the shorter side and center-cropped, which drops about 25% of the width of a 640×480 image.

## The full frame: CUDA Graphs and GPU pre-processing

**CUDA Graphs** record the engine's kernels once and replay them with a single launch. YOLO11n FP16, inference only:

| p50 | CPU launch time | Wall clock |
|---|---|---|
| Batch 1, normal → graph | 0.85 → 0.02 ms | 2.12 → 0.90 ms |
| Batch 8, normal → graph | 1.03 → 0.03 ms | 5.41 → 4.78 ms |

The outputs are identical. The gain is mostly removed gaps between kernel launches, so it is large at batch 1 and small at batch 8. It was only measured under WSL2; native Linux or Jetson may gain less.

**Pre-processing** (letterbox, normalize, upload) on the CPU, split (CPU resize, rest on the GPU, as Ultralytics does it), or fully on the GPU. Image in memory to detections back on the CPU, without JPEG decoding or NMS, using the CUDA Graph:

| Wall clock p50 | CPU | Split | GPU |
|---|---|---|---|
| COCO images, batch 1 | 2.79 ms | 1.64 ms | **1.31 ms** |
| COCO images, batch 8 | 12.12 ms | 9.01 ms | **7.10 ms** |
| 1920×1080, batch 1 | 2.88 ms | **1.78 ms** | 2.12 ms |
| 1920×1080, batch 8 | 13.52 ms | 10.01 ms | 10.59 ms |

- **Neither placement always wins.** Full-GPU is fastest on small images. At 1080p, uploading the whole frame costs more than resizing it on the CPU; at batch 8 the split and GPU modes are too close to rank.
- **The CPU version matches Ultralytics exactly; the GPU one is very close, not identical.** Resized pixels differ by at most 1 gray level. On 200 images enlarged to 1500 px, the CPU finds 1,089 objects, the GPU 1,086, and 1,082 match. mAP with GPU pre-processing was not measured.

**Nsight Systems** shows where a batch-1 frame goes (tracing adds overhead, so compare the columns rather than using them as latencies):

| | PyTorch FP32 | TensorRT FP16 | TensorRT FP16 + graph |
|---|---|---|---|
| Inference kernels | 371 | 190 | 190 |
| Inference launch calls | 371 | 190 | 1 |
| GPU busy / GPU span | 34% | 46% | 92% |

PyTorch and TensorRT differ in precision as well as in layer fusion here, so the kernel count does not come from fusion alone.

## Method

- YOLO: square 640×640 input for every backend. mAP on 4,500 val2017 images; the other 500 are held out, and INT8 is calibrated on 256 of them (64 for the depth model).
- Latency: 100 warm-up + 1,000 timed runs, CUDA events, model forward only. The full-frame and CUDA Graph tables use the wall clock.
- PyTorch and TensorRT both use TF32 for convolutions by default, so PyTorch → TensorRT TF32 isolates the engine's effect.
- Only one container uses the GPU at a time, so jobs cannot distort each other's timings.

## Usage

Needs WSL2, Docker and the NVIDIA Container Toolkit. Container: `nvcr.io/nvidia/pytorch:26.02-py3` (PyTorch 2.11, CUDA 13.1, TensorRT 10.15).

```bash
docker build -t trt-toolchain:dev .

./run.sh python scripts/split_coco.py                  # 500 calibration / 4,500 evaluation images
./run.sh python scripts/pipeline.py                    # YOLO11n: whole pipeline + summary table
```

`run.sh` holds a lock while a container is running, so a second GPU job waits for the first. For work that does not touch the GPU, `TRT_NO_LOCK=1 ./run.sh ...` skips the lock.

All three YOLO models, with the mixed-precision variant, and the comparison between them:

```bash
for m in n s m; do
    ./run.sh python scripts/pipeline.py --model yolo11$m.pt --precisions tf32 fp16 int8 int8-mixed
done
./run.sh python scripts/compare_models.py --out results/comparison.md
```

`compare_models.py` only compares rows from the same pipeline run, with at least 1,000 iterations and 256 calibration images. Rows from before the calibration fix stay in the CSVs but are rejected.

Depth Anything V2 Small, with `config.json`, `preprocessor_config.json` and `model.safetensors` from the Hugging Face repository `depth-anything/Depth-Anything-V2-Small-hf` in `models/depth_anything_v2_small/`:

```bash
./run.sh python scripts/depth_pipeline.py
```

CUDA Graphs, full frame and Nsight, on the YOLO11n FP16 engine:

```bash
./run.sh python scripts/bench_cuda_graph.py
./run.sh python scripts/bench_e2e.py                   # add --source-size 1920 1080 for 1080p frames
./run.sh python scripts/preprocess_gpu.py --num-images 200   # GPU vs. CPU pre-processing: pixels and detections
./run.sh python scripts/profile_nsight.py              # traces go to data/nsight/
```

Or run each YOLO step on its own:

```bash
./run.sh python scripts/bench.py                       # PyTorch latency
./run.sh python scripts/eval.py --images data/coco/splits/eval.txt
./run.sh python scripts/export_onnx.py                 # ONNX export + numerical check
./run.sh python scripts/build_engine.py --onnx models/yolo11n.onnx --precision fp16
./run.sh python scripts/bench_trt.py --engine models/yolo11n_fp16.engine --precision fp16
./run.sh python scripts/quantize_int8.py --onnx models/yolo11n.onnx --out models/yolo11n_int8-mixed.onnx \
    --exclude "/m/model.0/.*" "/m/model.23/.*"         # INT8 with first layer and head in FP16
./run.sh python scripts/build_engine.py --onnx models/yolo11n_int8-mixed.onnx --precision int8 \
    --out models/yolo11n_int8-mixed.engine
```

Profiling engines layer by layer:

```bash
for v in fp16 int8-mixed; do
    ./run.sh trtexec --loadEngine=models/yolo11n_$v.engine --shapes=images:8x3x640x640 \
        --dumpProfile --separateProfileRun --useSpinWait > results/profile_yolo11n_${v}_b8.txt 2>&1
done
python3 scripts/parse_profile.py results/profile_yolo11n_fp16_b8.txt results/profile_yolo11n_int8-mixed_b8.txt
./run.sh python scripts/inspect_engine.py models/yolo11n_fp16.layers.json models/yolo11n_int8-mixed.layers.json
```

Tests:

```bash
./run.sh python -m pytest tests
```

Results go to `results/*.csv`, and the pipelines write a comparison table to `results/summary_*.md`. Each export and build writes a JSON record to `models/`; quantization writes `models/*.quant.json`, including how many calibration images were really used.

## Roadmap

- [x] PyTorch baseline, ONNX export, TensorRT TF32 / FP16
- [x] Single command for the whole pipeline
- [x] INT8 with calibration and per-layer mixed precision
- [x] INT8 on a larger model (YOLO11s / YOLO11m)
- [x] A Transformer model (Depth Anything V2 Small)
- [x] Nsight profiling, GPU pre-processing, CUDA Graphs

## Contributions

**Po-Hung Sung** created the project and built its foundation, up to commit `848b14d`:

- The Docker / WSL2 environment, and the PyTorch baseline for latency and mAP
- ONNX export with a numerical check, the TensorRT TF32 / FP16 engine build, and the benchmark scripts
- The one-command pipeline with its summary table
- INT8 quantization with ModelOpt, the calibration / evaluation split, the per-layer profiling, and the YOLO11n mixed-precision experiments (first layer and detection head in FP16)
- For the later work: setting the goals and approving the downloads

**Claude** (Anthropic's AI, through Claude Code) wrote the work after that commit, at Po-Hung's request:

- INT8 on YOLO11s / YOLO11m, the `int8-mixed` pipeline option and `compare_models.py`
- The Depth Anything V2 Small pipeline (`depth_*.py`)
- GPU pre-processing, the full-frame benchmark, CUDA Graphs and the Nsight scripts
- Finding and fixing the ModelOpt calibration bug, and re-measuring the YOLO11n results
- Stricter checks for failed runs, NaN outputs and layers quantized by mistake, and the tests in `tests/`
- Running the final measurements on Po-Hung's machine, and updating this README and the [team log](docs/team-log.md) (in Chinese)

Claude's work was checked by automated tests and mostly reviewed by other Claude agents, not by an independent person.

Uses [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and [COCO](https://cocodataset.org).
