# LEBOT

A learning project: take a pretrained robot policy (ACT) and build the
low-latency inference path around it, the way a real robot stack would.

    simulator (fixed-rate control loop)  <-- shared memory -->  C++ / TensorRT inference server

The goal is to understand each layer by building it and measuring it, not to rush.
Every step gets a note in `docs/` and a row in the log below.

## Locked stack

| Layer | Pick | Why |
| --- | --- | --- |
| Policy | ACT (`lerobot/act_aloha_sim_transfer_cube_human`) | Single forward pass -> a chunk of 100 actions x 14 joints. Exports cleanly to ONNX/TensorRT and CUDA Graphs. SmolVLA is a stretch goal for later. |
| Simulator | MuJoCo via LeRobot `gym-aloha` | Pretrained checkpoints and eval work headless. |
| Process boundary | Two processes over POSIX shared memory | Mirrors a real robot: controller on one side, inference server on the other. |
| Profiling | Nsight Systems + NVTX ranges | Shows where every millisecond goes. |
| Black-box log | MCAP | Standard robotics log format, replayable in Foxglove/Rerun. |

## Plan

- **Week 1: baseline and measurement (no C++, no TensorRT).** Python eval, per-stage latency (p50/p95/p99), Nsight trace, reproduce the latency failure, ONNX export with parity check.
- **Week 2: the runtime.** TensorRT FP16 engine, C++ runtime with pinned memory, streams and CUDA Graph, async loop over shared memory, same task success rate.
- **Week 3: safety and write-up.** Watchdog and joint clamps, MCAP ring-buffer recorder, before/after table, write-up.

## Log

| Day | What | Result |
| --- | --- | --- |
| 0 | Repo + concepts note | see `docs/00-concepts.md` |
| 1A | Env setup on Mac, inspect ACT shapes | see `docs/day01-baseline.md` |

## Notes

- `docs/LEARNING_PLAN.md`: the full 3-week learning plan (day-by-day, methodology, risks, progress tracker).
- `docs/00-concepts.md`: what a policy, an action chunk and ACT are, and why latency matters.
