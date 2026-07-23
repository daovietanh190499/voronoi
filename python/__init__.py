"""Python / vanilla-PyTorch backend for modular Voronoi utilities.

Raytrace runs entirely on CUDA tensors via PyTorch (no radfoam, no Triton,
no custom CUDA extension build).
"""

from .Voronoi import Voronoi
from .delaunay_triangulation import delaunay_triangulation
from .build_adjacency import build_adjacency
from .raytrace import raytrace
from .sh import eval_sh, sh_dimension
from .render import accumulate

__all__ = [
    "Voronoi",
    "delaunay_triangulation",
    "build_adjacency",
    "raytrace",
    "eval_sh",
    "sh_dimension",
    "accumulate",
]
