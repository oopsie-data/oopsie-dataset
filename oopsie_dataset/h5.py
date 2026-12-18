"""Decode the string attributes of Oopsie HDF5 episodes."""

from __future__ import annotations

import json

import numpy as np


def as_str(v) -> str | None:
    """An HDF5 attribute or string dataset value as a Python str, or None."""
    if v is None:
        return None
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray):
        return as_str(v.item()) if v.size else None
    if isinstance(v, (np.bytes_, np.str_)):
        return as_str(v.tolist())
    return str(v)


def robot_profile(raw: str | None) -> dict:
    """The JSON robot profile of an episode as a dict; empty when missing or malformed."""
    if not raw:
        return {}
    try:
        d = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
    return d if isinstance(d, dict) else {}
