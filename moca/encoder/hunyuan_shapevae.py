"""Access to the frozen Hunyuan3D-2 ShapeVAE.

The VAE code is imported from a local clone of the Hunyuan3D-2 repository; only its
autoencoder package is loaded. The encoder wrapper that uses it is in
``hunyuan_shapevae_varlen.py``.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path


HUNYUAN_SCALE = 0.9999

VAE_KWARGS = {
    "embed_dim": 64,
    "num_freqs": 8,
    "point_feats": 4,
    "include_pi": False,
    "heads": 16,
    "width": 1024,
    "num_decoder_layers": 16,
    "qkv_bias": False,
    "qk_norm": True,
    "scale_factor": 0.9990943042622529,
    "geo_decoder_mlp_expand_ratio": 4,
    "geo_decoder_downsample_ratio": 1,
    "geo_decoder_ln_post": True,
}


def _import_shapevae(hunyuan_root: str):
    """Import ShapeVAE without triggering hy3dgen's package __init__ chain."""
    root = Path(hunyuan_root)
    for name, path in (
        ("hy3dgen", root / "hy3dgen"),
        ("hy3dgen.shapegen", root / "hy3dgen" / "shapegen"),
        ("hy3dgen.shapegen.models", root / "hy3dgen" / "shapegen" / "models"),
    ):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            sys.modules[name] = module
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from hy3dgen.shapegen.models.autoencoders import ShapeVAE

    return ShapeVAE


