# The release index

`release_index.parquet` has one row per episode of the release. `oopsie_dataset.release.load_index` reads it and adds two columns for the local copy.

| Column | Type | Content |
|---|---|---|
| `episode_key` | string | a stable id of the episode, the same in every release |
| `release_repo` | string | the Hub repo that holds the episode |
| `release_path` | string | its folder in that repo, `<lab>/<GGG>/<NNNNNN>` |
| `lab`, `episode` | string, int | the lab folder and the episode's number within the lab |
| `lab_id` | string | the lab |
| `language_instruction` | string | the instruction the episode was recorded with |
| `task` | string | `language_instruction` lowercased, with whitespace collapsed and surrounding punctuation stripped |
| `timestamp` | datetime | the recording time, where known |
| `robot_name`, `gripper_name`, `policy_name` | string | as the lab recorded them |
| `control_freq` | float | control frequency in Hz |
| `uses_mobile_base` | bool | the robot drives a mobile base |
| `biarm` | bool | two arms |
| `binary_gripper` | bool | the episode has a `gripper_binary` action |
| `dexterous_hand` | bool | more than one gripper value per arm, i.e. a hand |
| `gripper_dof` | int | gripper action values per arm |
| `action_space`, `robot_state_keys` | list of strings | the recorded action and state keys |
| `num_steps`, `duration_seconds` | int, float | length in steps and in seconds |
| `unified_arm`, `unified_end_effector` | string | the arm and end effector model, unified across labs |
| `end_effector_type` | string | `parallel_jaw`, `soft`, `dexterous_hand`, `tool` or `other` |
| `embodiment` | string | `<layout>/<arm>/<end effector>` |
| `policy_family`, `policy_class` | string | the model family and class of the policy that ran the episode |
| `frontier_group` | string | the model line of a frontier policy |
| `cameras` | list of strings | the unified names of the episode's videos |
| `split` | string | `train`, `id`, `od_task_id_scene` or `od_task_od_scene` |
| `lab_annotations` | list of structs | the lab's own annotations, also stored in `episode.h5` |
| `annotator_annotations` | list of structs | the OopsieData annotators' labels, described below |
| `episode_dir` | string | added by `load_index`: the episode's local folder |
| `downloaded` | bool | added by `load_index`: whether its `episode.h5` is on disk |

Each lab annotation holds `name`, `timestamp`, `success` (a score in [0, 1]), `outcome`, `failure_category`, `severity`, `episode_description` and `additional_notes`.

Each annotator annotation holds:

- the labels `outcome`, `failure_category`, `severity`, `episode_description` and `additional_notes`, and the `timestamp`;
- `temporal_segments`, each with `start` and `end` as inclusive frame indices, `type`, `label` and `failure_category`;
- `language_instruction`, the annotator's corrected instruction where it differs from the episode's, else null.

An episode has one annotator annotation per annotator who labeled it.
