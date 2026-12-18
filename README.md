# oopsie-dataset

> [!WARNING]
> **🚧 Closed beta: under development 🚧**
>
> OopsieData is in a closed beta. The releases are private and only accessible to the labs that contributed data. Commands, the release layout and the release index may still change between releases. Public access will follow soon; until then, please do not redistribute the data.

Download OopsieData releases from the Hugging Face Hub, read their episodes, and build training datasets from them.

OopsieData collects robot episodes, successes and failures, from many labs. This repository provides the necessary code to download and use a release version of the dataset.

For more information about the dataset, check out the [project website](https://oopsie-data.com).

## Install

```bash
pip install "oopsie-dataset @ git+https://github.com/oopsie-data/oopsie-dataset"
pip install "oopsie-dataset[rlds] @ git+https://github.com/oopsie-data/oopsie-dataset"   # to write RLDS datasets
```

We recommend you install the provided `oopsie-dataset` package with [uv](https://docs.astral.sh/uv/). You can use either `uv run` or activate the env and use the CLI command `oopsie-dataset` directly.

The command is `oopsie-dataset`. It does not clash with `oopsie-data`, the contributor tool of `oopsie-data-tools`, so both can be installed together.

## Access

During the closed beta, only contributing labs have access. If your lab contributed data, ask the OopsieData team for a read token. Pass it with `--token`, set `HF_TOKEN`, or save it once with `hf auth login` (careful, this might override personal tokens).

## Download

```bash
oopsie-dataset releases                                                            # every release and its commit
oopsie-dataset download --release oopsie-data-v0.9 --out data/                     # the whole release
oopsie-dataset download --release oopsie-data-v0.9 --out data/ --split eval        # only the eval set
oopsie-dataset download --release oopsie-data-v0.9 --out data/ --labs Araya TUD_JP # data from specific labs
oopsie-dataset download --release oopsie-data-v0.9 --out data/ --index-only        # only donwload the parquet metadata file
```

Every repo of a release is tagged with the release name. `--release NAME@COMMIT` reads the release index from a later commit of the index repo. This can be useful if you want to stay with the current data but get additional annotations that have been uploaded.

| `--split` | Episodes |
|---|---|
| `all` (default) | every episode |
| `train` | the episodes for training |
| `eval` | the held-out eval episodes, from their own repos |

`--labs` takes lab folder names or lab ids and combines with `--split`. Downloads are designed to be interruptible. If you run the same command again to fetch what is missing, or another `--split` or `--labs` to add to the folder already existing files will be skipped. `oopsie-dataset verify --release-dir data/oopsie-data-v0.9` checks every downloaded file against the Hub's sha256.

If you want to download only specific episodes, you can create a custom donwloader using the master index.

## Layout

```
data/oopsie-data-v0.9/
  release.json             the release name, its index, and the commit of every repo
  release_index.parquet    per-episode metadata
  source.json              the index commit
  oopsie-data-release-1/
    <lab>/<GGG>/<NNNNNN>/  episode NNNNNN of the lab
      episode.h5           actions, robot states, robot profile, instruction, the lab's annotations
      <camera>.mp4         one video per camera, named by its unified camera name
  oopsie-data-release-eval-1/
    ...
```

Camera names are unified across labs: `wrist`, `wrist_left`, `wrist_right`, `head`, `exterior_front`, `exterior_side`, `exterior_top`, `exterior_back` and `tactile`, with `_2`, `_3` for further cameras of the same placement and `_stereo` for the second image of a stereo pair. [docs/format.md](docs/format.md) describes `episode.h5`.
If you find an error with a camera's mapped name, please open a PR!

## The release index

```python
import polars as pl
from oopsie_dataset.release import load_index

index = load_index("data/oopsie-data-v0.9")
franka = index.filter(pl.col("robot_name") == "franka_research_3", pl.col("split") == "train")
print(franka.select("lab", "task", "cameras", "episode_dir"))
```
The index holds episode metadata and is a useful tool to obtain summary statistics or generate dataset filters for specific training workload.
For detailed information, see [docs/release-index.md](docs/release-index.md).

## Evaluation

`split` is `train` for training episodes, or one of three eval splits for the held-out episodes:

| `split` | Held out |
|---|---|
| `id` | episodes whose scene and task both remain in train |
| `od_task_id_scene` | a task never seen in train, in a scene that is |
| `od_task_od_scene` | a lab never seen in train |

Some originally contributed episodes are held-out from the public training set release since they correspond to evaluation data. Please contact the Oopsie-Data Team if you require the full raw data.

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

Since Oopsie-Data is a large and heterogenous dataset, there is no canonical training dataset (yet). Instead, we provide utilities to generate your own training dataset using `recipes`.

A recipe selects episodes and unifies their actions, states, rates and cameras into one layout, written as HDF5, LeRobot or RLDS:

```bash
oopsie-dataset training materialize --release-dir data/oopsie-data-v0.9 --recipe eef_quat --out training/
```

`--recipe` takes a recipe file or the name of a bundled recipe: `all_native`, `droid_joint_velocity`, `eef_quat`, `sample_images_rlds` (in [oopsie_dataset/recipes](oopsie_dataset/recipes)). Only downloaded episodes are used. The output's `manifest.parquet` lists every selected episode and why it was skipped, if it was. [docs/training.md](docs/training.md) describes the recipe settings.

If you find good training recipes, please open a PR to commit your configs! As Oopsie-Data is brand new, we are excited to see and share what training configurations work best for the community.

## License

The code is released under the [MIT license](LICENSE).

The data is released under [CC bY 4.0](https://creativecommons.org/licenses/by/4.0/). When using the data, please acknowledge the contributors listed below and provide a link to [https://oopsie-data.com]. Also, consider contributing your own data!

## Citation

If you use the Oopsie-Data Dataset for training or other workflows, please cite the following bibtex. We recommend an abridged citation using `et al.` in practice.

```bibtex
@misc{oopsie2026oopsiedata,
  title   = {Dataset for Oopsie-Data: A Large-Scale Community-Sourced Dataset of Diverse Robot Manipulation Failures},
  author  = {{Oopsie-Data Consortium} and
            Claas Voelcker and
            Arpit Bahety and
            Zhiyuan Paul Zhou and
            Renhao Wang and
            Siddhant Agarwal and
            Maria Attarian and
            Jiahui (Karen) Chen and
            Marcel Hussing and
            Carl Qi and
            Max Rudolph and
            Sriniket Ambatipudi and
            Matthew M Hong and
            Nicolas Espinosa-Dice and
            Xiaojie Wang and
            Yesh Dattatreya and
            Stephen Sheng and
            Luca Nunziante and
            Rousslan Fernand Julien Dossa and
            Lakshita Dodeja and
            Stefanie Tellex and
            Haoran Hao and
            Zheyuan Hu and
            Sriram Krishna and
            Kensuke Nakamura and
            Naveen Enock and
            Jeffrey Ichnowski and
            {Kshitiz} and
            Andrew Z. Li and
            Jojo Li and
            Junwon Seo and
            Robyn Wu and
            Yilin Wu and
            Haotian Zhan and
            Andrea Bajcsy and
            Zackory Erickson and
            David Held and
            Aviral Kumar and
            Jeff Schneider and
            Shubham Tulsiani and
            Matěj Kripner and
            Milan Straka and
            Yue Yin and
            Robert K. Katzschmann and
            Denis Tarasov and
            Chenyu Yang and
            Walker Byrnes and
            Yipu Chen and
            Vaibhav Saxena and
            Rohan Bansal and
            Yongxin Chen and
            Animesh Garg and
            Danfei Xu and
            Haoyu Xiong and
            Yilun Du and
            Paul Pacaud and
            Cordelia Schmid and
            Shizhe Chen and
            Sinjae Kang and
            John Won and
            Yonghoon Dong and
            Changyeon Kim and
            Yekyung Nah and
            Dongkyu Shin and
            Kimin Lee and
            Jinwoo Shin and
            Florian Seligmann and
            Pankhuri Vanjani and
            Ahmad Baki and
            Nils Blank and
            Zhendong Han and
            Maximilian Xiling Li and
            Zhuoyue Li and
            Thomas Roth and
            Jakub Suliga and
            Minh-Trung Tang and
            Rudolf Lioutikov and
            Gerhard Neumann and
            Richard Li and
            Yiran Tao and
            Amanda Sijia Cheng and
            Zhang-Wei Hong and
            Minyoung Hwang and
            Sunshine Jiang and
            Michal Lewkowicz and
            Jason Xinyu Liu and
            Tanmay Pranav Patel and
            Xiangzhou Sun and
            Nick Walker and
            Tianyue Zhou and
            Gloria Zhu and
            Pulkit Agrawal and
            Andreea Bobu and
            Mohamad H. Danesh and
            Amin Abyaneh and
            Hugo He and
            Anas Houssaini and
            Rayan Houssaini and
            Clark Shi and
            Hsiu-Chin Lin and
            David Meger and
            Jesse Silverberg and
            Daniel Lawson and
            Albert Zhan and
            Glen Berseth and
            Xuehui Yu and
            Haozhe Du and
            Tianrun Hu and
            Haikun Wang and
            Harold Soh and
            Kevin Angers and
            Rooholla Khorrambakht and
            Luca Macesanu and
            Joseph Amigo and
            Christopher Clark and
            Aditya Patil and
            Greta Perez-Haiek and
            Chen Feng and
            Ludovic Righetti and
            Miki Safronov-Yamamoto and
            Pratham Batra and
            Jaxon Poentis and
            Beining Han and
            Yixuan Huang and
            Tenny Yin and
            Mingtong Zhang and
            Liang Ji and
            Arya Paliwal and
            Samrat Sahoo and
            Jia Deng and
            Anirudha Majumdar and
            Dhruv Shah and
            Tom Silver and
            Takayuki Osa and
            Haruki Abe and
            Tomohiro Hashimoto and
            Kazuki Ota and
            Naoki Shitanda and
            Ville Kuosmanen and
            Praveen Selvaraj and
            Lorenzo Uttini and
            Kenan Yu and
            Paige Xu and
            Jaechan Lee and
            Yukyung Choi and
            Perry Dong and
            Zhanpeng He and
            Yunfan Jiang and
            Albert Lin and
            Zeyi Liu and
            Jiankai Sun and
            Wensi Ai and
            Lars Ankile and
            Qianzhong Chen and
            Yusuf Umut Ciftci and
            Karthik Dharmarajan and
            Evans Han and
            Huang Huang and
            Suning Huang and
            Wenlong Huang and
            Kuo-Han Hung and
            Hojune Kim and
            Li Fei-Fei and
            C. Karen Liu and
            Christopher Luey and
            Dorsa Sadigh and
            Ting Xu and
            Somil Bansal and
            Chelsea Finn and
            Mac Schwager and
            Shuran Song and
            Jiajun Wu and
            Ruohan Zhang and
            Cristiana de Farias and
            Theo Gruner and
            Erik Helmut and
            Siwei Ju and
            Claudius Kienle and
            Tim Schneider and
            Ken-Joel Simmoteit and
            Jan Peters and
            Vasily Toropov and
            Anthony Liang and
            Isabella Huang and
            Chen Xu and
            Sergey Zakharov and
            Quentin Rolland and
            Jean-Baptiste Mouret and
            {Mayran de Chamisso}, Fabrice and
            Maren Bennewitz and
            Jesper Mücke and
            Benno Wingender and
            Kuancheng Wang and
            Michael C. Yip and
            Haoyi Niu and
            Jagdeep Singh Bhatia and
            Andrew Wagenmaker and
            Koushil Sreenath and
            Francisco Affonso and
            Vardhan Dongre and
            Rohan Balchandani and
            Chirag Jitendra Chandnani and
            Jose Cuaran and
            Qinzhi Li and
            Melkior Ornik and
            Pranav Popuri and
            Gokul Puthumanaillam and
            Girish Chowdhary and
            John Reid and
            Yu Fang and
            Mingyu Ding and
            Sagnik Anupam and
            Long Le and
            Eric Eaton and
            Dinesh Jayaraman and
            Ricardo V. Godoy and
            João H. Aléssio and
            Matheus P. Angarola and
            Gianluca Capezzuto and
            Felipe Tommaselli and
            Marcelo Becker and
            Yigit Korkmaz and
            Ryan Li and
            Erdem Bıyık and
            Kevin Lin and
            Myoungkyu Seo and
            Gautam Narayan and
            Yuke Zhu and
            James Ross and
            Yifan Ruan and
            Kirill Utyashev and
            Natasha Yang and
            Igor Gilitschenski and
            Florian Shkurti and
            Jesse Zhang and
            Yuzhi Fan and
            Jinghao Liu and
            Marius Memmel and
            Rosario Scalise and
            Vattanary Tevy and
            Joshua Tran and
            Aaron Tsai and
            Chaoxiang Zhang and
            Dieter Fox and
            Abhishek Gupta and
            Kevin Sebastian Luck and
            Amina Mazlin and
            Coen van der Meijs and
            Jed Muff and
            Gabriella Pizzuto and
            Michael Przystupa and
            Nikola Radulov and
            Lilly Schwarzenbach and
            Xinrui Zu and
            Xiu Yuan and
            Tyler Dinh and
            Buzhao Liu and
            Noah Wolk and
            Jianing Ye and
            Chongjie Zhang and
            Kaixiang Zhao and
            Heiko Carrasco and
            Nathan Dennler and
            Lakshya Jain and
            Kelly Lee and
            Zicheng Teng and
            Prakrut Kotecha and
            Uksang Yoo and
            Tanush Chauhan and
            Sarthak Dayal and
            Rohan Deb and
            Hao Fu and
            Prathyusha Guduru and
            Luka Hofer and
            Montek Singh Kundan and
            Shuozhe Li and
            Andrew Liu and
            Kiyoung Om and
            Samyak Parajuli and
            Abhinav Peri and
            Sooraj Sathish and
            Praneel Seth and
            Jay Shim and
            Shuo Wen and
            Haoran Xu and
            Yajat Yadav and
            Bill Zheng and
            Jasper Gerigk and
            Gurpreet Singh Mukker and
            Junwei Quan and
            Chin-Hsuan Wu and
            Yang Xu and
            Greg Zetko and
            Shuhong Zheng and
            Masha Itkina and
            Amy Zhang and
            Peter Stone and
            Sergey Levine and
            Roberto Martín-Martín},
  year    = {2026},
  note    = {dataset release},
  url     = {https://github.com/oopsie-data/oopsie-dataset},
}
```
