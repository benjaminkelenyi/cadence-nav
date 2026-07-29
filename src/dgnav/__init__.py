"""cadence-nav — a dynamic-graph adapter for zero-shot Object-Goal Navigation.

Two pipelines share one substrate (see the README):

* **frozen policy** — :mod:`dgnav.dynamic_graph_env` hands a released NavGPT-2
  checkpoint the observation contract it expects, but built from live frontier
  detection instead of a pre-built Matterport3D connectivity graph. The
  re-detection cadence lives here, as ``redetect_every_n_steps``.
* **value map + discriminative stop** — :mod:`dgnav.value_map` explores and
  :mod:`dgnav.category_gate` decides when to commit, with no learned policy at
  all and no NavGPT-2 checkpoint required.

Nothing is imported eagerly: torch, habitat_sim and transformers are all loaded
lazily inside the modules that need them, so ``import dgnav`` stays cheap and
``--help`` works on a machine with no simulator installed.
"""

__version__ = "1.0.0"

__all__ = [
    "category_gate",
    "dynamic_graph_env",
    "frontier_detector",
    "grounding_utils",
    "habitat_utils",
    "live_feature_extractor",
    "object_detector",
    "object_point_cloud_map",
    "paths",
    "sam_localizer",
    "value_map",
    "viz",
]
