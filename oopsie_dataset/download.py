"""Download a release, or part of it, from the Hugging Face Hub.

A release is named, e.g. ``oopsie-data-v0.9``, and every repo of it carries that name as a tag.
The index repo holds, per release, the release index and ``release.json``, which pins every data
repo of the release to a commit. ``NAME@COMMIT`` reads the release index and manifest at another
commit of the index repo instead of the tag.

Downloads resume: running the command again into the same folder fetches only what is missing.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import polars as pl
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from oopsie_dataset.release import (
    EVAL,
    INDEX,
    MANIFEST,
    SOURCE,
    TRAIN,
    local_repo_dir,
    read_manifest,
)

INDEX_REPO = "OopsieData-Submissions/oopsie-data-release-index"
SPLITS = ("all", TRAIN, EVAL)


def log(message: str) -> None:
    print(message, file=sys.stderr)


def parse_release(spec: str) -> tuple[str, str]:
    """``(name, revision)`` of ``NAME`` (the tag) or ``NAME@COMMIT``."""
    name, _, commit = spec.partition("@")
    return name, commit or name


def list_releases(token: str | None = None, index_repo: str = INDEX_REPO) -> list[tuple[str, str]]:
    """``(name, commit)`` of every release tag of the index repo."""
    refs = HfApi(token=token).list_repo_refs(index_repo, repo_type="dataset")
    return sorted((t.name, t.target_commit) for t in refs.tags)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def fetch_index(spec: str, out: Path, token: str | None = None, index_repo: str = INDEX_REPO) -> Path:
    """Download the release index and manifest of ``spec`` into ``<out>/<name>``; returns that folder.

    A folder that already holds another release or another commit of the index is an error.
    """
    name, revision = parse_release(spec)
    api = HfApi(token=token)
    commit = api.dataset_info(index_repo, revision=revision).sha
    release_dir = Path(out) / name
    source = {"release": name, "index_repo": index_repo, "index_commit": commit}
    if (release_dir / SOURCE).is_file():
        held = json.loads((release_dir / SOURCE).read_text())
        if held != source:
            raise RuntimeError(f"{release_dir} holds {held['release']}@{held['index_commit']}; download {spec} elsewhere")
    release_dir.mkdir(parents=True, exist_ok=True)
    for filename in (MANIFEST, INDEX):
        path = hf_hub_download(index_repo, f"{name}/{filename}", repo_type="dataset", revision=commit, token=token)
        shutil.copyfile(path, release_dir / filename)
    manifest = read_manifest(release_dir)
    if manifest["name"] != name or sha256(release_dir / INDEX) != manifest["index_sha256"]:
        raise RuntimeError(f"{index_repo}@{commit}: {name}/{INDEX} does not match {name}/{MANIFEST}")
    (release_dir / SOURCE).write_text(json.dumps(source, indent=2) + "\n")
    return release_dir


def wanted_repos(release_dir: Path, split: str, labs: list[str] | None) -> dict[str, tuple[str, list[str] | None]]:
    """Repo -> ``(commit, allow_patterns)`` of the repos and lab folders to download."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    manifest = read_manifest(release_dir)
    groups = [TRAIN, EVAL] if split == "all" else [split]
    repos = {repo: commit for group in groups for repo, commit in manifest["repos"][group].items()}
    if not labs:
        return {repo: (commit, None) for repo, commit in repos.items()}
    index = pl.read_parquet(release_dir / INDEX, columns=["release_repo", "lab", "lab_id"])
    chosen = index.filter(pl.col("lab").is_in(labs) | pl.col("lab_id").is_in(labs))
    unknown = set(labs) - set(chosen["lab"].to_list()) - set(chosen["lab_id"].to_list())
    if unknown:
        raise ValueError(f"no episodes of {sorted(unknown)} in this release")
    out = {}
    for repo, lab_folders in chosen.group_by("release_repo").agg(pl.col("lab").unique().sort()).iter_rows():
        if repo in repos:
            out[repo] = (repos[repo], ["README.md", *(f"{lab}/**" for lab in lab_folders)])
    return out


def download(
    spec: str,
    out: Path,
    split: str = "all",
    labs: list[str] | None = None,
    token: str | None = None,
    workers: int = 8,
    index_repo: str = INDEX_REPO,
) -> Path:
    """Download the index of release ``spec`` and the episodes of ``split`` and ``labs``; returns the release folder."""
    release_dir = fetch_index(spec, out, token, index_repo)
    repos = wanted_repos(release_dir, split, labs)
    for i, (repo, (commit, patterns)) in enumerate(sorted(repos.items()), 1):
        log(f"[{i}/{len(repos)}] {repo}@{commit[:10]}" + (f" ({', '.join(patterns[1:])})" if patterns else ""))
        snapshot_download(
            repo,
            repo_type="dataset",
            revision=commit,
            local_dir=local_repo_dir(release_dir, repo),
            allow_patterns=patterns,
            token=token,
            max_workers=workers,
        )
    log(f"{release_dir}: {len(repos)} repo(s) downloaded")
    return release_dir


def verify(release_dir: Path, token: str | None = None) -> list[str]:
    """Paths of downloaded files whose sha256 differs from the Hub's at the pinned commit."""
    release_dir = Path(release_dir)
    api = HfApi(token=token)
    manifest = read_manifest(release_dir)
    bad = []
    for group in (TRAIN, EVAL):
        for repo, commit in manifest["repos"][group].items():
            local = local_repo_dir(release_dir, repo)
            if not local.is_dir():
                continue
            for entry in api.list_repo_tree(repo, repo_type="dataset", revision=commit, recursive=True):
                lfs = getattr(entry, "lfs", None)
                path = local / entry.path
                if lfs is None or not path.is_file():
                    continue
                expected = lfs.get("sha256") if isinstance(lfs, dict) else lfs.sha256
                if sha256(path) != expected:
                    bad.append(str(path))
    return bad
