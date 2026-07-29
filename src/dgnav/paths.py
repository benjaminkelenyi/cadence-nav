"""Dataset and checkpoint root resolution.

Every path the pipeline needs comes from here, resolved in this order:

1. an explicit ``--flag`` on the command line,
2. an environment variable,
3. a conventional relative location under ``$DGNAV_DATA_ROOT``.

Add new paths here rather than as argparse defaults elsewhere: scattered
absolute defaults are what stopped this running on another machine.
"""
from __future__ import annotations

import os
from pathlib import Path

_ENV = {
    "data_root": "DGNAV_DATA_ROOT",
    "hm3d_root": "HM3D_ROOT",
    "objectnav_root": "OBJECTNAV_ROOT",
    "navgpt2_root": "NAVGPT2_ROOT",
    "feature_cache": "DGNAV_FEATURE_CACHE",
}


def data_root() -> Path:
    """Umbrella directory the other defaults hang off. Defaults to ``./data``."""
    return Path(os.environ.get(_ENV["data_root"], "data")).expanduser()


def hm3d_root() -> Path:
    """HM3D scene meshes: ``<root>/<scene-id>/<hash>.basis.glb`` + navmeshes."""
    env = os.environ.get(_ENV["hm3d_root"])
    return Path(env).expanduser() if env else data_root() / "HM3D"


def objectnav_root() -> Path:
    """HM3D ObjectNav v2 episodes: ``<root>/<split>/content/<hash>.json.gz``."""
    env = os.environ.get(_ENV["objectnav_root"])
    return Path(env).expanduser() if env else hm3d_root() / "objectnav_hm3d_v2"


def navgpt2_root() -> Path:
    """Checkout of NavGPT-2, needed only by the frozen-policy pipeline.

    Supplies ``map_nav_src/`` (the ``r2r`` package and the vendored ``lavis``
    that owns EVA-CLIP-g). The value-map pipeline never touches this.
    """
    env = os.environ.get(_ENV["navgpt2_root"])
    return Path(env).expanduser() if env else data_root() / "NavGPT-2"


def feature_cache() -> Path:
    """Optional LMDB cache of extracted panorama features."""
    env = os.environ.get(_ENV["feature_cache"])
    return Path(env).expanduser() if env else data_root() / "feature_cache"


def describe() -> str:
    """Human-readable resolution report — useful in ``--help`` and bug reports."""
    rows = [
        ("DGNAV_DATA_ROOT", data_root()),
        ("HM3D_ROOT", hm3d_root()),
        ("OBJECTNAV_ROOT", objectnav_root()),
        ("NAVGPT2_ROOT", navgpt2_root()),
        ("DGNAV_FEATURE_CACHE", feature_cache()),
    ]
    width = max(len(k) for k, _ in rows)
    return "\n".join(
        f"  {k:<{width}}  {v}  {'' if v.exists() else '(missing)'}".rstrip()
        for k, v in rows
    )


if __name__ == "__main__":
    print("dgnav path resolution:")
    print(describe())
