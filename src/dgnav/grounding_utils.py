"""Stable public surface for the open-vocabulary grounding helpers.

These three functions are the live, load-bearing part of
:mod:`dgnav.stop_verifier`, whose ``StopVerifier`` class is a superseded
experiment. Import them from here;
``stop_verifier`` remains the implementation site so the legacy class keeps
working unchanged.
"""
from dgnav.stop_verifier import (  # noqa: F401
    _lazy_load_grounding_dino as load_grounding_dino,
    back_project_pixel_to_world,
    category_to_prompt,
)

__all__ = [
    "load_grounding_dino",
    "back_project_pixel_to_world",
    "category_to_prompt",
]
