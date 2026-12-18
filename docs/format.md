# Episode format

Each episode folder holds `episode.h5` and one `<camera>.mp4` per camera.

## `episode.h5`

Root attributes:

| Attribute | Content |
|---|---|
| `schema` | `oopsiedata_format_v1` |
| `episode_id`, `lab_id`, `operator_name` | as recorded by the lab |
| `language_instruction` | the task instruction |
| `robot_profile` | JSON: `robot_name`, `gripper_name`, `policy_name`, `is_biarm`, `uses_mobile_base`, `control_freq`, `camera_names`, `robot_state_keys`, `robot_state_joint_names`, `action_space`, and, where they apply, `action_joint_names` and the orientation representations |

Groups:

| Path | Content |
|---|---|
| `actions/<key>` | `(T, D)` float64 for every key of `action_space`; the other action keys are empty |
| `observations/robot_states/<key>` | `(T, D)` float64 for every key of `robot_state_keys`, at least `joint_position` and `gripper_position` |
| `observations/video_paths/<camera>` | the video's file name, `<camera>.mp4`, relative to the h5 |
| `episode_annotations/<name>/` | the lab's annotations as attributes: `success` in [0, 1], and `failure_description` and `taxonomy` (JSON with `failure_category` and `severity`) for failures |

Action keys are `joint_position`, `joint_velocity`, `cartesian_position`, `cartesian_velocity`, `gripper_position`, `gripper_velocity`, `gripper_binary`, `base_position` and `base_velocity`. A bimanual robot concatenates both arms in each key. `camera_names` in the profile and the keys of `video_paths` are the unified camera names of the release.

## Videos

One MP4 per camera, with about one frame per step. Faces are blurred.
