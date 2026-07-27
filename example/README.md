# Examples

Runnable demos for `voronoi_utils` (CUDA). From repo root:

```bash
export PYTHONPATH=.:./voronoi_utils/cuda/_ext
```

| Folder | Script | What it shows |
|--------|--------|----------------|
| `voronoi_csr/` | `main.py` | Random sites → Delaunay / kNN → CSR adjacency |
| `cvt/` | `main.py` | Blob density grid → `optimize_gcvt3d` → rebuild adjacency |
| `delaunay/` | `main.py` | gDel3D tetrahedra + dual CSR |
| `custom_parameter/` | `main.py` | Custom `ParamLayout` (not SH+density) |
| `radfoam/` | `train.py` | Full Radiant Foam–style COLMAP train loop |
