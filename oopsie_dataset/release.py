"""The local layout of a downloaded release.

A release downloads into one folder:

    release.json             the manifest: the release name, its index, and the commit of every repo
    release_index.parquet    one row per episode of the release
    source.json              the index repo and commit the release was downloaded from
    <repo>/<lab>/<GGG>/<NNNNNN>/episode.h5      one folder per episode, with one <camera>.mp4
                                                per camera, named by its unified camera name

``<repo>`` is the name of a release repo without its organization, e.g. ``oopsie-data-release-1``.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

MANIFEST = "release.json"
INDEX = "release_index.parquet"
SOURCE = "source.json"
EPISODE_H5 = "episode.h5"
TRAIN = "train"
EVAL = "eval"


def local_repo_dir(release_dir: Path, repo_id: str) -> Path:
    return Path(release_dir) / repo_id.split("/", 1)[1]


def read_manifest(release_dir: Path) -> dict:
    return json.loads((Path(release_dir) / MANIFEST).read_text())


def load_index(release_dir: Path) -> pl.DataFrame:
    """The release index, with ``episode_dir``, the local folder of each episode, and ``downloaded``."""
    release_dir = Path(release_dir)
    index = pl.read_parquet(release_dir / INDEX)
    dirs = [
        str(local_repo_dir(release_dir, repo) / path)
        for repo, path in zip(index["release_repo"].to_list(), index["release_path"].to_list())
    ]
    return index.with_columns(
        pl.Series("episode_dir", dirs, dtype=pl.String),
        pl.Series("downloaded", [(Path(d) / EPISODE_H5).is_file() for d in dirs], dtype=pl.Boolean),
    )


def episode_files(episode_dir: Path) -> dict[str, Path]:
    """``episode.h5`` and every video of one episode folder, by name (``h5`` or the camera name)."""
    episode_dir = Path(episode_dir)
    files = {"h5": episode_dir / EPISODE_H5}
    files.update({p.stem: p for p in sorted(episode_dir.glob("*.mp4"))})
    return files
