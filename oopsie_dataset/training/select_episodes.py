"""Select episodes with a recipe's filters and deterministic sampling.

``select_episodes`` takes an episode table with the columns of ``EPISODE_SCHEMA``, as made from
a release index by ``oopsie_dataset.training.materialize.release_episodes``. It filters by split,
repo kind, dataset, lab, robot, embodiment, length and outcome; ``max_episodes`` limits the
result using a stable rank derived from the episode key and seed.

An episode's boolean ``success`` comes from its latest annotation with a usable
success score or outcome. A score of at least 0.5 counts as success. Dated
annotations take priority, and ties use the first annotation in table order.
``success`` is null when no annotation has a usable label. ``failure_categories``
is the union of all annotation categories.
"""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timezone

import polars as pl

KEY = "episode_key"
# The success score of each annotation outcome.
OUTCOME_SUCCESS = {"success": 1.0, "success_suboptimal": 1.0, "success_side_effect": 1.0, "failure": 0.0}
UNIFIED_CAMERAS = pl.List(pl.Struct({"camera": pl.String, "name": pl.String}))
ANNOTATION = pl.Struct(
    {
        "name": pl.String,
        "timestamp": pl.String,
        "success": pl.Float64,
        "outcome": pl.String,
        "failure_category": pl.List(pl.String),
        "severity": pl.String,
        "episode_description": pl.String,
        "additional_notes": pl.String,
    }
)
# One row per episode. ``dataset_repo`` and ``repo_path`` locate the h5 in its repo, ``path`` on disk;
# ``split`` is ``train`` or an eval split; ``unified_cameras`` maps each recorded camera to its
# unified name; ``annotations`` are the lab's own annotations.
EPISODE_SCHEMA = {
    KEY: pl.String,
    "dataset_repo": pl.String,
    "repo_path": pl.String,
    "path": pl.String,
    "repo_kind": pl.String,
    "split": pl.String,
    "episode_id": pl.String,
    "lab_id": pl.String,
    "robot_name": pl.String,
    "gripper_name": pl.String,
    "policy_name": pl.String,
    "biarm": pl.Boolean,
    "binary_gripper": pl.Boolean,
    "dexterous_hand": pl.Boolean,
    "num_steps": pl.Int64,
    "duration_seconds": pl.Float64,
    "control_freq": pl.Float64,
    "language_instruction": pl.String,
    "task": pl.String,
    "annotations": pl.List(ANNOTATION),
    "unified_cameras": UNIFIED_CAMERAS,
}


def _annotation_time(timestamp: str | None) -> float:
    """Compare ISO and Unix timestamps, sorting undated annotations last."""
    if timestamp is None:
        return -math.inf
    try:
        seconds = float(timestamp)
    except ValueError:
        try:
            stamp = datetime.fromisoformat(timestamp.strip())
        except ValueError:
            return -math.inf
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.timestamp()
    return seconds if math.isfinite(seconds) else -math.inf


def episode_labels(annotations: list[dict] | None) -> tuple[bool | None, list[str]]:
    latest_success, latest_time = None, -math.inf
    categories = set()
    for a in annotations or []:
        success = a["success"] if a["success"] is not None else OUTCOME_SUCCESS.get(a["outcome"] or "")
        if success is not None:
            timestamp = _annotation_time(a.get("timestamp"))
            if latest_success is None or timestamp > latest_time:
                latest_success, latest_time = float(success) >= 0.5, timestamp
        categories.update(a["failure_category"] or [])
    return latest_success, sorted(categories)


def select_episodes(episodes: pl.DataFrame, recipe: dict) -> pl.DataFrame:
    sel = recipe["selection"]
    conditions = [
        pl.col("split").is_in(sel["splits"]),
        pl.col("repo_kind").is_in(sel["repo_kinds"]),
        pl.col("num_steps").fill_null(0) >= sel["min_steps"],
        pl.col("duration_seconds").fill_null(0) >= (sel["min_seconds"] or 0),
    ]
    for column, include, exclude in (
        ("dataset_repo", sel["datasets"], sel["exclude_datasets"]),
        ("lab_id", sel["labs"], sel["exclude_labs"]),
        ("robot_name", sel["robots"], None),
    ):
        if include:
            conditions.append(pl.col(column).is_in(include))
        if exclude:
            conditions.append(~pl.col(column).is_in(exclude).fill_null(False))
    for flag in ("biarm", "binary_gripper", "dexterous_hand"):
        if sel[flag] is not None:
            conditions.append(pl.col(flag).fill_null(False) == sel[flag])
    df = episodes.filter(pl.all_horizontal(conditions))
    labels = [episode_labels(a) for a in df["annotations"].to_list()]
    df = df.with_columns(
        pl.Series("success", [s for s, _ in labels], dtype=pl.Boolean),
        pl.Series("failure_categories", [c for _, c in labels], dtype=pl.List(pl.String)),
    )
    outcome = sel["outcome"]
    if outcome == "annotated":
        df = df.filter(pl.col("success").is_not_null())
    elif outcome == "success":
        df = df.filter(pl.col("success"))
    elif outcome == "failure":
        df = df.filter(~pl.col("success"))
    rank = pl.col(KEY).map_elements(
        lambda k: hashlib.sha1(f"{sel['seed']}:{k}".encode()).hexdigest(), return_dtype=pl.String
    )
    df = df.with_columns(rank.alias("_rank")).sort("_rank").drop("_rank")
    if sel["max_episodes"]:
        df = df.head(sel["max_episodes"])
    return df.sort("dataset_repo", "repo_path")
