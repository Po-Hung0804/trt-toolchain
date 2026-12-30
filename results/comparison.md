| Model | Variant | mAP50-95 (4500 images) | Batch 1 p50 (ms) | FP16 ref b1 (ms) | Speedup vs FP16 b1 | Batch 8 p50 (ms) | FP16 ref b8 (ms) | Speedup vs FP16 b8 |
|---|---|---|---|---|---|---|---|---|
| yolo11n | FP16 | 0.3882 | 2.05 | – | – | 5.25 | – | – |
| yolo11n | INT8 | 0.3772 | 2.58 | 2.05 | 0.80× | 9.14 | 5.25 | 0.57× |
| yolo11n | INT8 mixed | 0.3834 | 2.13 | 2.05 | 0.96× | 6.70 | 5.25 | 0.78× |
| yolo11s | FP16 | 0.4608 | 2.17 | – | – | 10.32 | – | – |
| yolo11s | INT8 | 0.4493 | 2.93 | 2.17 | 0.74× | 14.55 | 10.32 | 0.71× |
| yolo11s | INT8 mixed | 0.4586 | 2.61 | 2.17 | 0.83× | 11.62 | 10.32 | 0.89× |
| yolo11m | FP16 | 0.5075 | 3.81 | – | – | 23.98 | – | – |
| yolo11m | INT8 | 0.4946 | 5.42 | 3.81 | 0.70× | 31.54 | 23.98 | 0.76× |
| yolo11m | INT8 mixed | 0.5055 | 4.83 | 3.81 | 0.79× | 27.56 | 23.98 | 0.87× |

INT8 against FP16 (differences under 5% count as noise):

- yolo11n INT8: batch 1 slower than FP16 (0.80×), batch 8 slower than FP16 (0.57×)
- yolo11n INT8 mixed: batch 1 same as FP16 within noise (0.96×), batch 8 slower than FP16 (0.78×)
- yolo11s INT8: batch 1 slower than FP16 (0.74×), batch 8 slower than FP16 (0.71×)
- yolo11s INT8 mixed: batch 1 slower than FP16 (0.83×), batch 8 slower than FP16 (0.89×)
- yolo11m INT8: batch 1 slower than FP16 (0.70×), batch 8 slower than FP16 (0.76×)
- yolo11m INT8 mixed: batch 1 slower than FP16 (0.79×), batch 8 slower than FP16 (0.87×)

Runs used:

- yolo11n FP16: yolo11n_2026-12-25T00:21:34
  - rejected: 12 older benchmark(s) without a run id
- yolo11n INT8: yolo11n_2026-12-25T00:21:34
  - rejected: 1 older benchmark(s) without a run id
- yolo11n INT8 mixed: yolo11n_2026-12-25T00:21:34
  - rejected: 1 older benchmark(s) without a run id
- yolo11s FP16: yolo11s_2026-12-25T00:40:31
- yolo11s INT8: yolo11s_2026-12-25T00:40:31
- yolo11s INT8 mixed: yolo11s_2026-12-25T00:40:31
- yolo11m FP16: yolo11m_2026-12-25T00:58:41
- yolo11m INT8: yolo11m_2026-12-25T00:58:41
- yolo11m INT8 mixed: yolo11m_2026-12-25T00:58:41
