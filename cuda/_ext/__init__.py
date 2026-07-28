"""Load / build the voronoi_utils native CUDA extension."""

from __future__ import annotations

import sys
from pathlib import Path

_EXT = None
_ROOT = Path(__file__).resolve().parent


def get_ext():
    """Return compiled ``voronoi_utils_cuda_ext`` (builds on first use if needed)."""
    global _EXT
    if _EXT is not None:
        return _EXT

    # Prefer inplace .so next to this package
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

    try:
        import voronoi_utils_cuda_ext as ext  # type: ignore

        _EXT = ext
        return _EXT
    except ImportError:
        pass

    from torch.utils.cpp_extension import load

    csrc = _ROOT / "csrc"
    build_dir = _ROOT / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    _EXT = load(
        name="voronoi_utils_cuda_ext",
        sources=[
            str(csrc / "bindings.cpp"),
            str(csrc / "kernels.cu"),
            str(csrc / "gcvt_kernels.cu"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        build_directory=str(build_dir),
        verbose=False,
    )
    return _EXT
