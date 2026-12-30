#!/bin/bash
# Run a command in the project container.
# Only one container uses the GPU at a time (flock), so parallel jobs cannot distort each other's
# latency numbers. TRT_NO_LOCK=1 skips the lock for work that does not touch the GPU.
tty_flag=()
[ -t 0 ] && [ -t 1 ] && tty_flag=(-it)

lock=(flock /tmp/trt-toolchain-gpu.lock)
[ -n "${TRT_NO_LOCK:-}" ] && lock=()

exec "${lock[@]}" docker run --rm "${tty_flag[@]}" --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e YOLO_CONFIG_DIR=/workspace/proj/.ultralytics \
  -v ~/projects/trt-toolchain:/workspace/proj \
  trt-toolchain:dev "$@"
