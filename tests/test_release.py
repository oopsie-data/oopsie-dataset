import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import polars as pl
import pytest

from oopsie_dataset import download as dl
from oopsie_dataset.episode import frames, read_episode
from oopsie_dataset.release import (
    EPISODE_H5,
    INDEX,
    MANIFEST,
    load_index,
    local_repo_dir,
)
from oopsie_dataset.training.materialize import materialize, release_episodes

ORG = "Org"
TRAIN_REPO, EVAL_REPO = f"{ORG}/rel-1", f"{ORG}/rel-eval-1"
STEPS, RATE = 30, 10


def write_video(path: Path, n: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), RATE, (64, 48))
    for i in range(n):
        writer.write(np.full((48, 64, 3), i * 8 % 255, dtype=np.uint8))
    writer.release()


def write_episode(folder: Path, cameras: list[str]) -> None:
    folder.mkdir(parents=True)
    profile = {
        "robot_name": "franka", "gripper_name": "robotiq", "is_biarm": False, "control_freq": RATE,
        "camera_names": cameras, "robot_state_keys": ["joint_position", "gripper_position"],
        "action_space": ["joint_velocity", "gripper_position"],
    }
    t = np.linspace(0, 1, STEPS)[:, None]
    with h5py.File(folder / EPISODE_H5, "w") as f:
        f.attrs["robot_profile"] = json.dumps(profile)
        f.attrs["language_instruction"] = "pick up the cup"
        f["actions/joint_velocity"] = np.repeat(t, 7, axis=1)
        f["actions/gripper_position"] = t
        f["observations/robot_states/joint_position"] = np.repeat(t, 7, axis=1)
        f["observations/robot_states/gripper_position"] = t
        for cam in cameras:
            f[f"observations/video_paths/{cam}"] = f"{cam}.mp4"
            write_video(folder / f"{cam}.mp4", STEPS)


def index_row(key, repo, lab, n, split, cameras):
    return {
        "episode_key": key, "release_repo": repo, "release_path": f"{lab}/000/{n:06d}", "lab": lab, "episode": n,
        "lab_id": lab, "language_instruction": "pick up the cup", "task": "pick up the cup", "robot_name": "franka",
        "gripper_name": "robotiq", "policy_name": None, "control_freq": float(RATE), "uses_mobile_base": False,
        "biarm": False, "binary_gripper": False, "dexterous_hand": False, "gripper_dof": 1,
        "action_space": ["joint_velocity", "gripper_position"], "robot_state_keys": ["joint_position", "gripper_position"],
        "num_steps": STEPS, "duration_seconds": STEPS / RATE, "cameras": cameras, "split": split,
        "lab_annotations": [{"name": "lab", "timestamp": "1", "success": 1.0, "outcome": None, "failure_category": [],
                             "severity": None, "episode_description": None, "additional_notes": None}],
        "annotator_annotations": [],
    }


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "data" / "v1"
    rows = [
        index_row("k1", TRAIN_REPO, "LabA", 0, "train", ["exterior_side", "wrist"]),
        index_row("k2", TRAIN_REPO, "LabB", 0, "train", ["exterior_front", "wrist"]),
        index_row("k3", EVAL_REPO, "LabA", 0, "id", ["exterior_side", "wrist"]),
        index_row("k4", TRAIN_REPO, "LabB", 1, "train", ["wrist"]),
    ]
    for r in rows[:3]:
        write_episode(local_repo_dir(root, r["release_repo"]) / r["release_path"], r["cameras"])
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(root / INDEX)
    manifest = {
        "name": "v1", "index": INDEX, "index_sha256": hashlib.sha256((root / INDEX).read_bytes()).hexdigest(),
        "repos": {"train": {TRAIN_REPO: "c-train"}, "eval": {EVAL_REPO: "c-eval"}},
    }
    (root / MANIFEST).write_text(json.dumps(manifest))
    return root


def test_load_index_and_read_episode(release):
    index = load_index(release)
    assert index.filter(pl.col("downloaded"))["episode_key"].to_list() == ["k1", "k2", "k3"]
    episode = read_episode(index["episode_dir"][0])
    assert episode.actions["joint_velocity"].shape == (STEPS, 7)
    assert set(episode.videos) == {"exterior_side", "wrist"}
    assert next(frames(episode.videos["wrist"])).shape == (48, 64, 3)


def test_materialize_from_release(release, tmp_path):
    episodes = release_episodes(release)
    assert episodes.filter(pl.col("path").is_null())["episode_key"].to_list() == ["k4"]
    recipe = tmp_path / "small.yaml"
    recipe.write_text(
        "name: small\nformats: [hdf5, lerobot]\nrate_hz: 5\n"
        "selection: {min_seconds: 1}\n"
        "actions: {keys: [joint_velocity, gripper_position]}\nstate: {keys: [joint_position, gripper_position]}\n"
        "cameras: {image_size: [48, 64], roles: {wrist: [wrist], scene: [exterior_*]}}\n"
    )
    out = materialize(recipe, episodes, tmp_path / "training", workers=1)
    assert (out / "lerobot" / "meta").is_dir()
    manifest = pl.read_parquet(out / "manifest.parquet").sort("episode_key")
    assert manifest["episode_key"].to_list() == ["k1", "k2"]
    assert manifest["status"].to_list() == ["written", "written"]
    with h5py.File(out / "episodes" / "k1.h5") as f:
        assert f["action/joint_velocity"].shape == (15, 7)
        assert json.loads(f.attrs["camera_sources"]) == {"wrist": "wrist", "scene": "exterior_side"}


def test_parse_release():
    assert dl.parse_release("v1") == ("v1", "v1")
    assert dl.parse_release("v1@abc") == ("v1", "abc")


def test_wanted_repos_by_split_and_lab(release):
    assert dl.wanted_repos(release, "eval", None) == {EVAL_REPO: ("c-eval", None)}
    assert set(dl.wanted_repos(release, "all", None)) == {TRAIN_REPO, EVAL_REPO}
    assert dl.wanted_repos(release, "train", ["LabA"]) == {TRAIN_REPO: ("c-train", ["README.md", "LabA/**"])}
    with pytest.raises(ValueError, match="LabC"):
        dl.wanted_repos(release, "all", ["LabC"])


def test_fetch_index_checks_the_manifest_and_the_folder(release, tmp_path, monkeypatch):
    hub = {f"v1/{MANIFEST}": release / MANIFEST, f"v1/{INDEX}": release / INDEX}

    class Api:
        def __init__(self, token=None):
            pass

        def dataset_info(self, repo, revision):
            return type("Info", (), {"sha": "abc" if revision == "v1" else revision})

    monkeypatch.setattr(dl, "HfApi", Api)
    monkeypatch.setattr(dl, "hf_hub_download", lambda repo, filename, **_: str(hub[filename]))
    out = tmp_path / "fresh"
    assert dl.fetch_index("v1", out) == out / "v1"
    assert json.loads((out / "v1" / "source.json").read_text())["index_commit"] == "abc"
    assert dl.fetch_index("v1@abc", out) == out / "v1"
    with pytest.raises(RuntimeError, match="elsewhere"):
        dl.fetch_index("v1@def", out)
