"""Read one released episode: its arrays, robot profile, attributes and videos."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import h5py
import numpy as np

from oopsie_dataset.h5 import as_str, robot_profile
from oopsie_dataset.release import EPISODE_H5
from oopsie_dataset.videos import episode_videos


@dataclass
class Episode:
    """``actions`` and ``states`` map each recorded key to a ``(T, D)`` array; ``videos`` maps each
    camera's unified name to its mp4. ``attrs`` holds the h5's root attributes, among them
    ``language_instruction`` and ``lab_id``."""

    actions: dict[str, np.ndarray]
    states: dict[str, np.ndarray]
    profile: dict
    attrs: dict[str, str | None]
    videos: dict[str, Path]

    @property
    def control_freq(self) -> float:
        return float(self.profile.get("control_freq") or 0.0)


def _arrays(group) -> dict[str, np.ndarray]:
    if not isinstance(group, h5py.Group):
        return {}
    out = {}
    for name, ds in group.items():
        if isinstance(ds, h5py.Dataset) and ds.shape is not None and ds.size:
            value = np.asarray(ds, dtype=np.float64)
            out[name] = value.reshape(len(value), -1)
    return out


def read_episode(episode_dir: Path) -> Episode:
    """The episode in ``episode_dir``, a folder ``<repo>/<lab>/<GGG>/<NNNNNN>`` of a release."""
    path = Path(episode_dir) / EPISODE_H5
    with h5py.File(path, "r") as f:
        actions = _arrays(f.get("actions"))
        states = _arrays(f.get("observations/robot_states"))
        attrs = {k: as_str(v) for k, v in f.attrs.items() if k != "robot_profile"}
        profile = robot_profile(as_str(f.attrs.get("robot_profile")))
    return Episode(actions, states, profile, attrs, episode_videos(path, EPISODE_H5))


def frames(video: Path) -> Iterator[np.ndarray]:
    """Every frame of ``video`` as an ``(H, W, 3)`` RGB array."""
    capture = cv2.VideoCapture(str(video))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
