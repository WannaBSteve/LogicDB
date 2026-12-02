"""Offline answer metrics for benchmark predictions."""

from __future__ import annotations

import re
from typing import Any


def normalize_answer(value: Any) -> str:
    text = str(value or "").strip().lower()
    return re.sub(r"\s+", " ", text)


def exact_answer_match(prediction: Any, reference: Any) -> bool:
    return normalize_answer(prediction) == normalize_answer(reference)
