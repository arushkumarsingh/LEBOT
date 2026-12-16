# Day 1: Environment and baseline

Status: **Part A done (Mac, setup + understanding). Part B waits for the GPU box.**
Project pace: one week, so there is no rush. Understanding comes before speed.

## Part A: setup and first look (done on the Mac)

### Versions (pinned in `pyproject.toml` / `uv.lock`)

| Item | Value |
| --- | --- |
| Python | 3.12 (LeRobot 0.7.1 requires >= 3.12) |
| LeRobot | 0.7.1 with the `aloha` extra (pulls in `gym-aloha`, MuJoCo) |
| PyTorch | 2.15.0 |
| Install | `uv sync --python 3.12` (about 2 minutes) |

Reproduce on any machine: `uv sync --python 3.12`.

### What the model actually is (printed by `baseline/inspect_policy.py`, not guessed)

| Fact | Value |
| --- | --- |
| Checkpoint | `lerobot/act_aloha_sim_transfer_cube_human` |
| Parameters | 51.6 M |
| Input 1 | `observation.images.top`: one camera, `(3, 480, 640)` |
| Input 2 | `observation.state`: `(14,)` joint positions |
| Output | `action`: `(14,)` per step, and `chunk_size = 100` steps per call |
| `n_action_steps` | 100 (the robot plays the whole chunk before asking again) |
| Temporal ensembling | off (`temporal_ensemble_coeff = None`) |
| Vision backbone | ResNet-18 |
| Transformer | `dim_model` 512, 8 heads, 4 encoder layers, 1 decoder layer |

Corrections to the plan's earlier assumptions:
- There is **one camera** (`top`), not several.
- The backbone is **ResNet-18**, and the model is **51.6 M** parameters.
- Temporal ensembling is **off** by default: the baseline plays 100 actions, then
  calls the model again. Chunk blending is something *we* may add later.
- The image is `(3, 480, 640)`: channels first, which is the layout the
  RT-DETR preprocess kernel already produced.

### How to read this model (map it to RT-DETR, which you already know)

| RT-DETR (last project) | ACT (this project) |
| --- | --- |
| Image goes through a CNN backbone (ResNet-50) | Image goes through a CNN backbone (ResNet-18) |
| Transformer encoder over image features | Transformer encoder over image features **plus the joint-state token** |
| Decoder with 300 learned object queries | Decoder with **100 learned queries** |
| Each query becomes a box + class | Each query becomes **one future action** (14 numbers) |
| Output: set of detections | Output: **a 100-step trajectory** |

Same family of idea: "learned queries ask the encoded scene a question, and
each query's answer is one output row". There the rows were objects, here they
are time steps of motion. That is why one forward pass gives a whole chunk.

### What this means for latency

- The model is called **once per 100 control ticks**, not every tick. At a 50 Hz
  control rate (to verify on the box), that is one call every ~2 seconds.
- So most ticks cost almost nothing, and **one tick in 100 pays the full
  inference time**. A per-tick p99 therefore equals roughly "the inference
  spike", which is exactly the tail a robot cares about.
- If inference takes longer than the time left in the current chunk, the arm has
  no next action. In the synchronous baseline the sim simply waits (time stops
  for the simulated robot). On a real robot time does not wait. Day 4 simulates
  the consequences by injecting stalls.

### Concept questions (answer in your own words, below)

1. What is the shape of one action chunk, and why not predict one action per call?
2. At 50 Hz with a 60 ms model, what happens if the model is called every tick?
   And if it is called once per 100 ticks?
3. Which of the four stages (`obs_preprocess`, `h2d_transfer`, `policy_forward`,
   `d2h_and_env_step`) do you expect to dominate? Write the guess *before* we measure.

My answers:

1. _(write here)_
2. _(write here)_
3. _(write here)_

## Part B: on the GPU box (todo)

- [ ] Rent box, run the checklist in `LEARNING_PLAN.md` section 3.3.
- [ ] `git clone` the repo, `uv sync --python 3.12`, confirm `torch.cuda.is_available()`.
- [ ] Headless MuJoCo rendering works (`MUJOCO_GL=egl`).
- [ ] Run LeRobot's evaluation for 10 episodes on the checkpoint, save a video.
- [ ] Record success count (ground truth), sim control rate and steps per episode.
- [ ] Copy results back, delete the box.
