# voronoi_utils bench results (RTX 2060)

Native CUDA + **packed half4 adjacent-offsets** + camera `trace_benchmark` (2026-07-23).

| Scene | PSNR vu | PSNR rf | Bench FPS vu | Bench FPS rf | gap |
|------:|--------:|--------:|-------------:|-------------:|----:|
| bonsai | 30.0564 | 30.0563 | **140.07** | 142.28 | −1.6% |
| room | 31.9886 | 31.9880 | **117.52** | 120.43 | −2.4% |
| counter | 27.7344 | 27.7344 | **98.54** | 101.40 | −2.8% |
| bonsai_1k | 25.2448 | 25.83* | **373.43** | 425.92 | −12.3% |

\* bonsai_1k rf PSNR ref is full 37-view; this row is 5-view average.

Before half4 (same protocol): bonsai 86 / room 71 / counter 51 / bonsai_1k 281 Bench FPS.

```bash
export PYTHONPATH=/mnt/data/research:/mnt/data/research/voronoi_utils/cuda/_ext
python voronoi_utils/benchmarks/bench_demo_all.py --scenes bonsai,room,counter,bonsai_1k
```
