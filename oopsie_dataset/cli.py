"""``oopsie-dataset``: list, download, check and summarize OopsieData releases, and build training data.

    oopsie-dataset releases
    oopsie-dataset download --release oopsie-data-v0.9 --out data/ [--split eval] [--labs LAB ...]
    oopsie-dataset verify --release-dir data/oopsie-data-v0.9
    oopsie-dataset info --release-dir data/oopsie-data-v0.9
    oopsie-dataset training materialize --release-dir data/oopsie-data-v0.9 --recipe eef_quat --out training/

The Hugging Face token comes from ``--token``, else ``HF_TOKEN``, else a saved ``hf auth login``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

from oopsie_dataset import download as dl
from oopsie_dataset.release import load_index


def _token(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--token", default=None, help="Hugging Face token; default: HF_TOKEN or a saved login")


def _release_dir(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--release-dir", type=Path, required=True, help="The downloaded release, e.g. data/oopsie-data-v0.9")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="oopsie-dataset", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("releases", help="List the published releases")
    _token(p)

    p = sub.add_parser("download", help="Download a release, or its eval set, labs or index only")
    p.add_argument("--release", required=True, metavar="NAME[@COMMIT]",
                   help="Release name, e.g. oopsie-data-v0.9; NAME@COMMIT reads its index at a later commit of the index repo")
    p.add_argument("--out", type=Path, required=True, help="Folder the release is downloaded into, as <out>/<name>")
    p.add_argument("--split", choices=dl.SPLITS, default="all", help="eval: only the held-out eval episodes; train: only the rest")
    p.add_argument("--labs", nargs="+", default=None, help="Only these labs")
    p.add_argument("--index-only", action="store_true", help="Only the release index and manifest")
    p.add_argument("--workers", type=int, default=8)
    _token(p)

    p = sub.add_parser("verify", help="Check every downloaded file against the Hub's sha256")
    _release_dir(p)
    _token(p)

    p = sub.add_parser("info", help="Summarize a downloaded release")
    _release_dir(p)

    training = sub.add_parser("training", help="Build training datasets").add_subparsers(dest="training_command", required=True)
    p = training.add_parser("materialize", help="Build the dataset of a recipe from a downloaded release")
    _release_dir(p)
    p.add_argument("--recipe", required=True, help="A recipe file, or the name of a bundled recipe, e.g. eef_quat")
    p.add_argument("--out", type=Path, required=True, help="The dataset is written to <out>/<recipe name>")
    p.add_argument("--work-dir", type=Path, default=None, help="Where it is built; default: --out")
    p.add_argument("--workers", type=int, default=8)
    return parser


def info(release_dir: Path) -> None:
    index = load_index(release_dir)
    print(f"{release_dir}: {index.height} episodes, {index['downloaded'].sum()} downloaded")
    summary = index.group_by("split").agg(pl.len().alias("episodes"), pl.col("downloaded").sum(), pl.col("lab").n_unique().alias("labs"))
    print(summary.sort("split"))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "releases":
        for name, commit in dl.list_releases(args.token):
            print(f"{name}\t{commit}")
    elif args.command == "download":
        if args.index_only:
            print(dl.fetch_index(args.release, args.out, args.token))
        else:
            print(dl.download(args.release, args.out, args.split, args.labs, args.token, args.workers))
    elif args.command == "verify":
        bad = dl.verify(args.release_dir, args.token)
        for path in bad:
            print(f"mismatch: {path}")
        print(f"{len(bad)} file(s) differ from the Hub", file=sys.stderr)
        return 1 if bad else 0
    elif args.command == "info":
        info(args.release_dir)
    elif args.command == "training":
        from oopsie_dataset.training.materialize import materialize, release_episodes

        materialize(args.recipe, release_episodes(args.release_dir), args.out, args.work_dir, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
