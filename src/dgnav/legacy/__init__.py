"""Branches that are kept for provenance but support no published result.

``stop_head`` / ``stop_head_v2`` are learned STOP-probability heads from an
abandoned line of work. The paper's stop-decision ladder is entirely
detector-based and never uses them; they are retained only so the optional
``--stop_head_v2`` flag on ``eval_navgpt2.py`` does not dangle.
"""
