"""Build a training dataset from a YAML recipe and an episode table.

Selects episodes (``select_episodes``), computes each robot's gripper range,
unifies every episode into ``<work>/episodes/<episode_key>.h5`` with one video
per camera role, and writes the recipe's formats with a manifest of every
selected episode and why it was skipped, if it was. Unified episodes are reused
while their source file, recipe settings and code are unchanged.

``release_episodes`` makes the episode table of a downloaded release.

Usage:
    oopsie-dataset training materialize --release-dir <dir> --recipe <recipe file or name> --out <dir>
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import polars as pl
import yaml

from oopsie_dataset.pools import process_pool
from oopsie_dataset.progress import Progress
from oopsie_dataset.release import EPISODE_H5, load_index
from oopsie_dataset.training.prepare_episode import gripper_job, robot_id, unify_episode
from oopsie_dataset.training.recipe import (
    CONTRIBUTOR,
    has_action_or_state,
    load_recipe,
    unify_hash,
)
from oopsie_dataset.training.select_episodes import EPISODE_SCHEMA, KEY, select_episodes
from oopsie_dataset.training.vector_layout import build_layout
from oopsie_dataset.training.writers.registry import writer

LABELS = ["episode_id", "lab_id", "robot_name", "language_instruction", "task", "success", "failure_categories"]
OUTPUTS = ("manifest.parquet", "layout.json", "recipe.yaml")


def log(message: str) -> None:
    print(message, file=sys.stderr)


def release_episodes(release_dir: Path) -> pl.DataFrame:
    """The episode table of a downloaded release; ``path`` is null for episodes not downloaded."""
    index = load_index(release_dir)
    path = pl.concat_str(pl.col("episode_dir"), pl.lit(f"/{EPISODE_H5}"))
    return index.select(
        KEY,
        pl.col("release_repo").alias("dataset_repo"),
        pl.concat_str(pl.col("release_path"), pl.lit(f"/{EPISODE_H5}")).alias("repo_path"),
        pl.when(pl.col("downloaded")).then(path).alias("path"),
        pl.lit(CONTRIBUTOR).alias("repo_kind"),
        "split",
        pl.lit(None, dtype=pl.String).alias("episode_id"),
        "lab_id", "robot_name", "gripper_name", "policy_name", "biarm", "binary_gripper", "dexterous_hand",
        "num_steps", "duration_seconds", "control_freq", "language_instruction", "task",
        pl.col("lab_annotations").alias("annotations"),
        pl.col("cameras").list.eval(pl.struct(pl.element().alias("camera"), pl.element().alias("name"))).alias("unified_cameras"),
    ).cast({k: v for k, v in EPISODE_SCHEMA.items() if k != "unified_cameras"})


def gripper_extents(jobs: list[tuple[str, Path]], workers: int) -> list[tuple[str, tuple[float, float] | None]]:
    """``(robot, (min, max))`` of the gripper position of every ``(robot, path)``."""
    with process_pool(max_workers=workers) as pool:
        return list(pool.map(gripper_job, jobs, chunksize=16))


def gripper_ranges(extents: list[tuple[str, tuple[float, float] | None]]) -> dict[str, tuple[float, float]]:
    ranges: dict[str, tuple[float, float]] = {}
    for robot, extent in extents:
        if extent is not None:
            lo, hi = ranges.get(robot, extent)
            ranges[robot] = (min(lo, extent[0]), max(hi, extent[1]))
    return ranges


def unify_job(
    row: dict, path: Path, episodes_dir: Path, recipe: dict, uhash: str, ranges: dict[str, tuple[float, float]]
) -> tuple:
    """The ``unify_episode`` arguments of one episode table row whose h5 is at ``path``."""
    timing = None if has_action_or_state(recipe) else (row["num_steps"], row["control_freq"])
    return (
        row[KEY], row["repo_path"], path, episodes_dir, recipe, uhash, ranges.get(robot_id(row)),
        row["unified_cameras"], timing,
    )


def run_unify(pool, jobs: list[tuple], results: list[dict], progress: Progress) -> None:
    """``unify_episode`` of every job in ``pool``, appending to ``results`` in order."""
    for result in pool.map(unify_episode, jobs, chunksize=1):
        if result.get("traceback"):
            log(result.pop("traceback"))
        results.append(result)
        progress.tick(len(results))


def unify_rows(rows: list[dict], recipe: dict, uhash: str, ranges: dict, episodes_dir: Path, workers: int) -> list[dict]:
    """``unify_episode`` of every row, in order, reading each h5 at the row's ``path``."""
    results: list[dict] = []
    progress = Progress(len(rows), "episode(s) unified")
    jobs = [unify_job(r, Path(r["path"]), episodes_dir, recipe, uhash, ranges) for r in rows]
    with process_pool(max_workers=workers) as pool:
        run_unify(pool, jobs, results, progress)
    return results


def manifest_frame(rows: list[dict], results: list[dict], episodes_dir: Path) -> pl.DataFrame:
    """The manifest of every selected episode; removes unified episodes no longer included."""
    manifest = pl.DataFrame(
        [
            {KEY: r[KEY], "dataset_repo": r["dataset_repo"], "repo_path": r["repo_path"], **{c: r[c] for c in LABELS}, **res}
            for r, res in zip(rows, results)
        ],
        schema_overrides={"success": pl.Boolean, "failure_categories": pl.List(pl.String), "episode_id": pl.String},
        infer_schema_length=None,
    )
    for column in ("num_steps", "fps", "action_widths", "state_widths", "cameras", "actions_from_states", "filled_steps", "reason"):
        if column not in manifest.columns:
            manifest = manifest.with_columns(pl.lit(None).alias(column))
    keep = {f"{k}.h5" for k in manifest.filter(pl.col("status").is_in(["written", "reused"]))[KEY]}
    for path in episodes_dir.glob("*.h5"):
        if path.name not in keep:
            path.unlink()
            shutil.rmtree(episodes_dir / path.stem, ignore_errors=True)
    return manifest


def unify_selected(
    selected: pl.DataFrame,
    recipe: dict,
    episodes_dir: Path,
    workers: int,
    extents: Callable[[list[tuple[str, Path]]], list] | None = None,
    unify: Callable[[list[dict], dict, str, dict], list[dict]] | None = None,
) -> pl.DataFrame:
    """Unify every selected episode and return the manifest.

    ``extents`` and ``unify`` replace the local gripper extents and unification passes, e.g. to
    split them across machines; by default both run here with ``workers`` processes.
    """
    episodes_dir.mkdir(parents=True, exist_ok=True)
    rows = list(selected.iter_rows(named=True))
    uhash = unify_hash(recipe)
    ranges = {}
    if has_action_or_state(recipe):
        jobs = [(robot_id(r), Path(r["path"])) for r in rows]
        ranges = gripper_ranges(extents(jobs) if extents else gripper_extents(jobs, workers))
    results = (
        unify(rows, recipe, uhash, ranges) if unify
        else unify_rows(rows, recipe, uhash, ranges, episodes_dir, workers)
    )
    return manifest_frame(rows, results, episodes_dir)


def report(name: str, manifest: pl.DataFrame) -> pl.DataFrame:
    """Log the outcome of every episode and return the included ones."""
    counts = Counter(manifest["status"].to_list())
    log(f"{name}: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
    for reason, n in Counter(manifest.filter(pl.col("reason").is_not_null())["reason"].to_list()).most_common(10):
        log(f"  {n:>6}  {reason}")
    included = manifest.filter(pl.col("status").is_in(["written", "reused"]))
    if included.is_empty():
        raise RuntimeError(f"{name}: no episode could be unified")
    return included


def export(work: Path, recipe: dict, manifest: pl.DataFrame, included: pl.DataFrame) -> None:
    """Write the manifest, layout, recipe and every format of the recipe into ``work``."""
    layout = build_layout(recipe, included)
    manifest.write_parquet(work / "manifest.parquet")
    (work / "layout.json").write_text(json.dumps(layout, indent=2))
    (work / "recipe.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    for fmt in recipe["formats"]:
        write = writer(fmt)
        if write is None:
            continue
        target = work / fmt
        shutil.rmtree(target, ignore_errors=True)
        log(f"{recipe['name']}: writing {fmt}")
        write(work / "episodes", target, included, layout, recipe)


def publish(work: Path, dest: Path, formats: list[str]) -> None:
    """Copy the finished dataset from ``work`` to ``dest``, replacing an earlier copy.

    ``rsync -aH`` keeps hard links, so videos the formats share are copied once.
    """
    partial = dest.with_name(f".{dest.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    names = [*OUTPUTS, *("episodes" if f == "hdf5" else f for f in formats)]
    sources = [str(work / n) for n in names if (work / n).exists()]
    subprocess.run(["rsync", "-aH", *sources, f"{partial}/"], check=True)
    old = dest.with_name(f".{dest.name}.old")
    shutil.rmtree(old, ignore_errors=True)
    if dest.exists():
        dest.rename(old)
    partial.rename(dest)
    shutil.rmtree(old, ignore_errors=True)


def finish(recipe: dict, work: Path, out: Path, manifest: pl.DataFrame) -> tuple[Path, pl.DataFrame]:
    """Export the unified episodes and copy them to ``out/<name>``; returns that folder and the included rows."""
    name = recipe["name"]
    included = report(name, manifest)
    export(work, recipe, manifest, included)
    dest = out / name
    if dest.resolve() != work.resolve():
        log(f"{name}: copying to {dest}")
        publish(work, dest, recipe["formats"])
    log(f"{name}: {included.height} episode(s) in {dest}")
    return dest, included


def materialize(recipe_path: str | Path, episodes: pl.DataFrame, out: Path, work_dir: Path | None = None, workers: int = 8) -> Path:
    """Build the dataset of ``recipe_path`` from ``episodes``; returns ``<out>/<name>``."""
    recipe = load_recipe(recipe_path)
    work = (work_dir or out) / recipe["name"]
    available = episodes.filter(pl.col("path").is_not_null())
    selected = select_episodes(available, recipe)
    log(f"{recipe['name']}: {selected.height} episode(s) selected from {available.height} on disk")
    if available.height < episodes.height:
        log(f"  {episodes.height - available.height} episode(s) of the index are not downloaded")
    manifest = unify_selected(selected, recipe, work / "episodes", workers)
    return finish(recipe, work, out, manifest)[0]
