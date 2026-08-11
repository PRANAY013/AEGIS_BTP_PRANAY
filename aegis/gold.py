"""Ground-truth ("gold") quality labels for the distilled judge (M4).

In the offline mock world the oracle is EXACT: ``providers.quality_label_from_answer``
returns the true label (canonical vs degraded), so the judge's student-vs-gold
comparison is a genuine ground-truth evaluation, not a proxy. For a REAL
deployment you plug in human labels via a file here -- the machinery is complete
either way (DESIGN.md §11.5).

File formats:
  * JSON: {"<answer text>": 0|1, ...}
  * CSV : answer,label   (one per line)
"""
from __future__ import annotations

import csv
import json
import os
from typing import Optional


def load_gold(path: Optional[str]) -> Optional[dict[str, int]]:
    """Load a human gold map (answer_text -> 0/1), or None if no file given."""
    if not path or not os.path.exists(path):
        return None
    if path.endswith(".json"):
        with open(path) as fh:
            return {str(k): int(v) for k, v in json.load(fh).items()}
    with open(path, newline="") as fh:
        rows = [r for r in csv.reader(fh) if len(r) >= 2]
    return {str(r[0]): int(r[1]) for r in rows}


def gold_label(answer: str, gold_map: Optional[dict[str, int]]) -> int:
    """Human label if present for this answer, else the exact mock-world oracle."""
    if gold_map is not None and answer in gold_map:
        return int(gold_map[answer])
    from .judge import quality_label_from_answer
    return quality_label_from_answer(answer)
