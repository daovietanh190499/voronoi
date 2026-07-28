# voronoi_utils bench results (RTX 2060)

Native CUDA + packed half4 + camera `trace_benchmark`, **after SH-template/host opts** (2026-07-28).

Full table: `documents/radfoam_main_output/bench_vu_opt_v1/SUMMARY.md`

| Scene | PSNR vu | Bench FPS vu | Bench FPS rf | VU/RF |
|------:|--------:|-------------:|-------------:|------:|
| bonsai | 30.0564 | 141.14 | 142.32 | 99.2% |
| room | 31.9886 | 118.34 | 119.79 | 98.8% |
| counter | 27.7344 | 100.68 | 101.33 | 99.4% |
| kitchen | 28.6806 | 84.12 | 83.91 | 100.2% |
| garden | 24.4265 | 47.64 | 47.63 | 100.0% |
| bicycle | 20.9919 | 40.62 | 40.84 | 99.5% |
| stump | 23.6918 | 42.89 | 42.89 | 100.0% |

```bash
export PYTHONPATH=/mnt/data/research:/mnt/data/research/voronoi_utils/cuda/_ext
python voronoi_utils/benchmarks/bench_demo_all.py \
  --scenes bonsai,room,counter,kitchen,garden,bicycle,stump \
  --out documents/radfoam_main_output/bench_vu_opt_v1
```
