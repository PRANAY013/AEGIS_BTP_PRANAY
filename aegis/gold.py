"""Backwards-compatible shim: gold label helpers live in ``aegis.judge``.

File formats:
  * JSON: {"<answer text>": 0|1, ...}
  * CSV : answer,label   (one per line)
"""
from __future__ import annotations

from .judge import gold_label, load_gold

__all__ = ["gold_label", "load_gold"]
