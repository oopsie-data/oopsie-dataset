# oopsie-dataset

Download OopsieData releases from the Hugging Face Hub, read their episodes, and build training datasets from them.

OopsieData collects robot episodes, successes and failures, from many labs. A release lays out every episode the same way, with faces blurred, and ships a release index with one row per episode: its lab, task, robot, cameras, split and annotations.

## Install

```bash
pip install "oopsie-dataset @ git+https://github.com/oopsie-data/oopsie-dataset"
pip install "oopsie-dataset[rlds] @ git+https://github.com/oopsie-data/oopsie-dataset"   # to write RLDS datasets
```

With [uv](https://docs.astral.sh/uv/), from a clone: `uv sync`, then prefix every command with `uv run`.

The command is `oopsie-dataset`. It does not clash with `oopsie-data`, the contributor tool of `oopsie-data-tools`, so both can be installed together.

## Access

The releases are private while they are prepared. Ask the OopsieData team for a read token. Pass it with `--token`, set `HF_TOKEN`, or save it once with `hf auth login`.

## Download

```bash
oopsie-dataset releases                                                     # every release and its commit
oopsie-dataset download --release oopsie-data-v0.9 --out data/              # the whole release
oopsie-dataset download --release oopsie-data-v0.9 --out data/ --split eval # only the eval set
oopsie-dataset download --release oopsie-data-v0.9 --out data/ --labs Araya TUD_JP
oopsie-dataset download --release oopsie-data-v0.9 --out data/ --index-only
```

Every repo of a release is tagged with the release name, and the release's `release.json` pins each repo to a commit, so a release always downloads the same files. `--release NAME@COMMIT` reads the release index from a later commit of the index repo, for example one with corrected annotations; the episodes stay those of the release.

| `--split` | Episodes |
|---|---|
| `all` (default) | every episode |
| `train` | the episodes for training |
| `eval` | the held-out eval episodes, from their own repos |

`--labs` takes lab folder names or lab ids and combines with `--split`. A download resumes: run the same command again to fetch what is missing, or another `--split` or `--labs` to add to the folder. `oopsie-dataset verify --release-dir data/oopsie-data-v0.9` checks every downloaded file against the Hub's sha256, and `oopsie-dataset info --release-dir ...` counts the episodes per split.

## Layout

```
data/oopsie-data-v0.9/
  release.json             the release name, its index, and the commit of every repo
  release_index.parquet    one row per episode
  source.json              the index commit this folder was downloaded from
  oopsie-data-release-1/
    <lab>/<GGG>/<NNNNNN>/  episode NNNNNN of the lab, in groups of 1000
      episode.h5           actions, robot states, robot profile, instruction, the lab's annotations
      <camera>.mp4         one video per camera, named by its unified camera name
  oopsie-data-release-eval-1/
    ...
```

Camera names are unified across labs: `wrist`, `wrist_left`, `wrist_right`, `head`, `exterior_front`, `exterior_side`, `exterior_top`, `exterior_back` and `tactile`, with `_2`, `_3` for further cameras of the same placement and `_stereo` for the second image of a stereo pair. [docs/format.md](docs/format.md) describes `episode.h5`.

## The release index

```python
import polars as pl
from oopsie_dataset.release import load_index

index = load_index("data/oopsie-data-v0.9")
franka = index.filter(pl.col("robot_name") == "franka_research_3", pl.col("split") == "train")
print(franka.select("lab", "task", "cameras", "episode_dir"))
```

`load_index` adds `episode_dir`, the local folder of each episode, and `downloaded`. [docs/release-index.md](docs/release-index.md) lists every column.

## Evaluation

`split` is `train` for training episodes, or one of three eval splits for the held-out episodes:

| `split` | Held out |
|---|---|
| `id` | episodes whose scene and task both remain in train |
| `od_task_id_scene` | a task never seen in train, in a scene that is |
| `od_task_od_scene` | a lab never seen in train |

Never train on eval episodes. Further episodes of the held-out tasks and labs, beyond the eval set, are not released, so the train set never shows them.

## Read an episode

```python
from oopsie_dataset.episode import frames, read_episode

episode = read_episode(franka["episode_dir"][0])
episode.actions["joint_velocity"]      # (T, 7)
episode.states["gripper_position"]     # (T, 1)
episode.attrs["language_instruction"]
first = next(frames(episode.videos["wrist"]))   # (H, W, 3) RGB
```

## Training data

A recipe selects episodes and unifies their actions, states, rates and cameras into one layout, written as HDF5, LeRobot or RLDS:

```bash
oopsie-dataset training materialize --release-dir data/oopsie-data-v0.9 --recipe eef_quat --out training/
```

`--recipe` takes a recipe file or the name of a bundled recipe: `all_native`, `droid_joint_velocity`, `eef_quat`, `sample_images_rlds` (in [oopsie_dataset/recipes](oopsie_dataset/recipes)). Only downloaded episodes are used. The output's `manifest.parquet` lists every selected episode and why it was skipped, if it was. [docs/training.md](docs/training.md) describes the recipe settings.

## License

The code is released under the [MIT license](LICENSE).

The data: TODO: dataset license.

## Citation

TODO: citation.
