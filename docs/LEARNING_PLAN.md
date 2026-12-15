# LEBOT Learning Plan

A three-week, learning-first plan for building a low-latency inference path
around a pretrained robot policy (ACT). The point is not the finished artifact.
The point is that at the end you can explain every layer, defend every number,
and rebuild it from memory.

How to use this document:
- Work one day at a time. Do not start a day until the previous day's
  checkpoint questions are answered in your own words (write them in the day's note).
- Each day has the same shape: **Learn, Build, Measure, Deliver, Checkpoint**.
- If a day overruns, take the buffer day. Never skip a checkpoint to catch up.
- Commands and library APIs below are the intended path. Anything marked
  **(verify)** depends on the current LeRobot / TensorRT version; check the
  docs for the version you install and record the exact version in the log.

---

## 0. Goal, scope and non-goals

**Goal.** Take `lerobot/act_aloha_sim_transfer_cube_human`, and build:

1. A measured Python baseline (where every millisecond goes).
2. A TensorRT FP16 engine with proven output parity.
3. A C++ runtime (pinned memory, streams, CUDA Graph) that serves the policy
   to a simulator process over shared memory.
4. A deterministic safety layer (watchdog, clamps) and a black-box recorder.
5. A write-up with before/after latency tables and Nsight timelines.

**Non-goals** (explicitly out of scope, to prevent drift):
- Training or fine-tuning any model.
- Real hardware. Simulation only.
- SmolVLA or any iterative/flow-matching policy, until Week 3 stretch.
- Multi-GPU, cloud serving, Kubernetes, Triton Inference Server.
- Beating state of the art. We want correct, measured and understood.

**What "done" means for the whole project.** You can, without notes, draw the
two-process architecture, state the p50/p95/p99 before and after for each
stage, explain why each optimisation helped using the Nsight trace, and say
what you did not do and why.

---

## 1. Where you start (your background mapped to this project)

| You already know | Where it shows up here | What is genuinely new |
| --- | --- | --- |
| CUDA kernels, grids, blocks, threads | Preprocess kernel, reading Nsight kernel timelines | TensorRT as a graph compiler, CUDA Graphs |
| Signal-processing pipelines with deadlines | 50 Hz control loop, chunk handoff, watchdog | Policy semantics, action chunking, temporal ensembling |
| Strong Python, GIL, profiling | Baseline loop, NVTX instrumentation | Python-vs-C++ latency tax measured on a GPU timeline |
| C++ multithreading, ring buffers | Shared-memory slots, black-box ring buffer | Lock-free cross-process protocols, memory ordering |
| (Previous project) RT-DETR on TensorRT | Export, `trtexec`, runtime skeleton, benchmark discipline | Multi-input model (image + state), transformer policy, closed-loop evaluation |

New conceptual territory (budget extra time for these):
- **Closed-loop evaluation.** A detector is judged per image. A policy is judged
  by whether the robot completes a task over many steps. Small output errors
  can compound. This is why parity checks (Week 1 Day 5, Week 2) matter more here.
- **Imitation learning basics.** Enough to read the ACT paper and know what the
  model was trained to do. We do not train.
- **Shared-memory protocols.** Two processes, no locks, correct publication.

---

## 2. Glossary (read first, refer back)

- **Observation.** Camera frame(s) plus robot joint state at one instant.
- **Action.** Target joint positions the controller should command next.
- **Policy.** Function observation -> action(s). Here, a neural network.
- **Imitation learning.** Learning a policy from recorded human demonstrations.
- **Action chunk.** A block of future actions (ACT: 100 steps x 14 DoF) from one forward pass.
- **Temporal ensembling.** Blending overlapping chunks so motion stays smooth.
- **Control rate / tick.** Fixed-frequency loop (50 Hz = 20 ms per tick).
- **Deadline miss.** The next command was not ready when the tick fired.
- **ALOHA.** Bimanual robot setup; sim version has two arms, 14 DoF total.
- **MuJoCo.** Physics simulator. **gym-aloha** is the Gymnasium environment around it.
- **ONNX.** Portable graph format; our bridge from PyTorch to TensorRT.
- **TensorRT engine.** GPU- and version-specific compiled network.
- **FP16 / INT8 / FP8.** Reduced-precision modes; FP16 first, others only with measured parity.
- **Pinned (page-locked) memory.** Host memory the GPU can DMA directly; needed for async copies.
- **CUDA stream.** Ordered queue of GPU work; different streams may overlap.
- **CUDA Graph.** A recorded sequence of GPU work replayed with one launch, removing per-kernel launch cost.
- **NVTX.** Named ranges you insert so they show up in the Nsight timeline.
- **Nsight Systems (`nsys`).** Timeline profiler for CPU threads, CUDA API calls, kernels, copies.
- **Shared memory (POSIX shm).** Memory region two processes map; the transport between sim and server.
- **Watchdog.** Independent check that forces a safe state if a deadline or limit is violated.
- **MCAP.** Container format for time-stamped robotics messages; opens in Foxglove/Rerun.
- **p50 / p95 / p99.** Latency percentiles. Control cares about the tail (p99), not the mean.

---

## 3. Environment plan

### 3.1 Two machines, two roles

| Machine | Used for | Notes |
| --- | --- | --- |
| This Mac | Reading, writing, editing, Python baseline on CPU, docs | No NVIDIA GPU. Nsight, NVTX, TensorRT cannot run here. |
| Linux + NVIDIA GPU | Everything from Day 3 on (profiling, TensorRT, C++ runtime) | Rent by the hour only for GPU days; script the setup so rebuilding is cheap. |

Decision for the learner (record the choice in the log on Day 1):
start the Python baseline on the Mac or go straight to a GPU box. Either works;
the GPU box avoids MuJoCo rendering friction on macOS.

### 3.2 Reproducible setup rule

Every setup step lands in a script (`scripts/setup_linux.sh`) the moment it
works, because the GPU box will be deleted between sessions to save money.
Pin versions: Python, PyTorch, LeRobot commit, CUDA, TensorRT, driver. Write
them in `docs/versions.md` as you go.

### 3.3 GPU-box checklist (rent, verify, then work)

1. `nvidia-smi` shows the GPU; note model, driver, VRAM.
2. `nvcc --version` and TensorRT (`trtexec --help`) available; note versions.
3. `nsys --version` works (Nsight Systems CLI).
4. Headless MuJoCo rendering works (`MUJOCO_GL=egl` or `osmesa`) **(verify)**.
5. Disk: 20 GB free minimum (models, videos, traces, engines).
6. Write all outputs into the repo or a synced folder before deleting the box.

---

## 4. Repository layout (grows as we go)

    LEBOT/
      README.md
      docs/
        LEARNING_PLAN.md        this file
        00-concepts.md          concepts note
        versions.md             exact versions used (fill as we go)
        dayNN-*.md              one note per day: what, why, numbers, answers
      scripts/
        setup_linux.sh          reproducible GPU-box setup
        run_baseline.sh
      baseline/
        eval_baseline.py        Week 1: instrumented Python loop
        export_onnx.py          Week 1 Day 5
      runtime/                  Week 2: C++ TensorRT runtime
        CMakeLists.txt
        src/ include/
      shm/                      shared-memory protocol (shared header)
      safety/                   Week 3: watchdog and clamps
      recorder/                 Week 3: MCAP ring-buffer recorder
      results/                  tables, traces, screenshots, videos (small ones)

---

## 5. Measurement methodology (applies to every number we report)

Bad numbers are worse than no numbers. Rules:

1. **Warm up.** Discard the first 20 inference calls (CUDA context, cuDNN
   autotune, allocator growth, TensorRT lazy init).
2. **Enough samples.** At least 500 calls per configuration; report p50, p95, p99, max.
3. **Synchronise honestly.** GPU work is asynchronous. Time GPU stages with CUDA
   events or `torch.cuda.synchronize()` before reading the clock, otherwise you
   measure launch time, not execution time.
4. **Separate stages.** Stage times must sum to roughly the end-to-end time.
   If they do not, find the missing time before moving on.
5. **Same inputs.** Use fixed recorded observations for microbenchmarks; use
   seeds for closed-loop runs.
6. **Record the environment.** GPU, driver, clocks, power mode, versions, date.
   Lock clocks if the box allows it **(verify)**; otherwise report variance.
7. **Profiling overhead exists.** `nsys` slows things down slightly. Use it to
   see structure and gaps, use un-profiled runs for the final numbers.
8. **Report the tail.** For control, p99 and max matter more than the mean.
9. **One change at a time.** Each optimisation gets its own before/after row.

Standard results table (copy for every experiment):

| Config | obs_preprocess | h2d | forward | d2h+step | end-to-end | p50 | p95 | p99 | success |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

---

## 6. Week 1: Baseline and measurement (no C++, no TensorRT)

Theme: **before optimising anything, know exactly where the time goes and what
"correct" looks like.** Success here is a trustworthy baseline and a ground-truth
success rate.

### Day 1: Environment and headless baseline

- **Learn.**
  - Read `docs/00-concepts.md` and answer its three checkpoint questions in `docs/day01-baseline.md`.
  - Read the ACT paper's abstract, architecture figure and the action-chunking
    section (not the full paper). Goal: be able to say what goes in and what comes out.
  - Skim the LeRobot README and the `lerobot/act_aloha_sim_transfer_cube_human` model card.
- **Build.**
  - Set up the environment (Section 3). Install LeRobot with the ALOHA sim
    extras **(verify extras name for the installed version)**.
  - Run the library's own evaluation on the pretrained checkpoint for 10 episodes,
    headless, saving rollout video **(verify exact CLI/entry point)**.
- **Measure.**
  - Task success rate over 10 episodes (ground truth for the rest of the project).
  - Wall-clock time per episode, rough only.
- **Deliver.**
  - `docs/day01-baseline.md`: versions, command used, success count, a link or
    path to one success and one failure video, answers to the concept questions.
- **Checkpoint.**
  1. What are the exact shapes and meanings of the policy inputs and outputs? Print them from the loaded model; do not guess.
  2. How many environment steps per episode, and at what control rate does the sim step?
  3. Watch a failure video. What did the arm do wrong, and could latency plausibly explain it?

### Day 2: Instrument the Python loop with NVTX

- **Learn.**
  - What NVTX is and how ranges show up in Nsight.
  - GPU asynchrony: why `time.time()` around a CUDA call can lie.
  - The shape of an ACT inference call: what preprocessing the library does.
- **Build.**
  - A standalone `baseline/eval_baseline.py` (aim for under ~120 lines): load the
    pretrained policy, step the environment, run N control steps.
  - Wrap four stages with `torch.cuda.nvtx.range_push/range_pop`:
    `obs_preprocess`, `h2d_transfer`, `policy_forward`, `d2h_and_env_step`.
  - Add proper timing with CUDA events or synchronisation (Section 5, rule 3).
- **Measure.**
  - 500 inference calls after 20 warm-up: p50/p95/p99 per stage and end-to-end.
  - Check: stage sum vs end-to-end. Explain any gap.
- **Deliver.**
  - Script plus the first results table in `docs/day02-instrumentation.md`.
- **Checkpoint.**
  1. Which stage dominates, and did it match your Day 1 guess? Why or why not?
  2. Is the policy called every control tick, or once per chunk? What does that do to the numbers' meaning?
  3. What would break if you removed the synchronisation before reading the clock?

### Day 3: Capture an Nsight Systems trace

- **Learn.**
  - Nsight Systems UI: CUDA HW row, CUDA API row, NVTX row, OS runtime row, CPU thread rows.
  - What to look for: idle GPU gaps, synchronous copies, allocation or GC spikes.
- **Build.**
  - Run `nsys profile -t cuda,nvtx,osrt -o baseline_act --force-overwrite true python baseline/eval_baseline.py`.
  - Open the report (on the GPU box over X/remote, or copy the `.nsys-rep` to a local machine with the Nsight viewer).
- **Measure.**
  - Fraction of the forward-pass window during which the GPU is actually busy.
  - Count of kernel launches per inference call.
  - Any `cudaMemcpy` (synchronous) calls and their durations.
- **Deliver.**
  - Annotated screenshots in `results/`, plus `docs/day03-nsight.md` with
    three findings, each pointing at a specific region of the trace.
- **Checkpoint.**
  1. Where is the GPU idle and what is the CPU doing at that moment?
  2. Which copies are synchronous, and why?
  3. If you could remove one thing from this timeline, which would give the biggest win, and what is your evidence?

### Day 4: Reproduce the latency failure mode

- **Learn.**
  - Synchronous vs asynchronous control: what happens to a chunked policy when inference is late.
  - What a stale chunk looks like physically (arm pauses, overshoots, drops the cube).
- **Build.**
  - Add a knob to the baseline to inject a fixed stall (40 ms, 80 ms) in the
    inference step, and one to raise the control rate.
  - Run the same seeded episodes for each setting.
- **Measure.**
  - Success rate versus injected stall (0, 40, 80 ms), same seeds.
  - Keep one failure video per setting.
- **Deliver.**
  - `docs/day04-failure-mode.md`: table of stall vs success, links to videos,
    a paragraph explaining the mechanism in your own words.
- **Checkpoint.**
  1. At what stall does success measurably degrade? Is it a cliff or a slope?
  2. What exactly did the arm do wrong in the failed runs?
  3. Which of the later components (async server, chunk handoff, watchdog) addresses which part of this failure?

### Day 5: Baseline spec and ONNX export

- **Learn.**
  - What ONNX export needs: fixed shapes, traceable control flow, supported ops.
  - How to compare two implementations: max abs error, mean abs error, and a task-level check.
- **Build.**
  - `baseline/export_onnx.py`: export the policy with fixed shapes
    (image `[1, 3, 480, 640]`, qpos `[1, 14]`) **(verify the actual input names
    and whether the model takes one or several cameras and extra inputs)**.
  - Run ONNX Runtime on the same inputs; compare against PyTorch.
- **Measure.**
  - Max abs error and mean abs error between PyTorch and ONNX Runtime; target
    `< 1e-4` on outputs for FP32 **(if exceeded, find out whether it is a real
    bug or accumulated float noise before proceeding)**.
- **Deliver.**
  - Export script, parity numbers, and the Week 1 summary table + best Nsight
    screenshot in the README.
- **Checkpoint.**
  1. List every export problem you hit and how you resolved it.
  2. Is parity measured on one input or many? Use several real observations from rollouts.
  3. Write the Week 1 conclusion in five sentences: baseline numbers, biggest inefficiency, what Week 2 must fix.

### Week 1 exit criteria

- [ ] Baseline task success rate recorded with seeds and versions.
- [ ] Per-stage p50/p95/p99 table, stage sum matches end-to-end.
- [ ] Nsight trace with three annotated findings.
- [ ] Latency-vs-success experiment with videos.
- [ ] ONNX export with parity within tolerance.
- [ ] Day notes written with checkpoint answers.

---

## 7. Week 2: The runtime

Theme: **replace the Python path with a C++ TensorRT runtime, keep accuracy, and
prove the latency win on a timeline.**

### Day 6: TensorRT FP16 engine and parity

- **Learn.**
  - What `trtexec` does and what the build flags mean (`--fp16`, shapes, workspace).
  - Why engines are GPU/version specific, and what that means for CI and deployment.
  - Reuse of the RT-DETR project's lessons: constant folding with onnxsim, name-based tensor I/O.
- **Build.**
  - `scripts/build_engine.sh`: ONNX -> simplify -> `trtexec` FP16 engine.
  - A parity script comparing TensorRT FP16 outputs to PyTorch on real observations.
- **Measure.**
  - Max/mean abs diff on action chunks; `trtexec` latency percentiles for FP32 vs FP16.
- **Deliver.**
  - `docs/day06-engine.md` with build log, parity table, engine latency.
- **Checkpoint.**
  1. Is the FP16 difference small compared with the spacing between consecutive actions? (Judge errors in task units, not just in 1e-x.)
  2. Which layers (if any) are precision sensitive?
  3. What would you do if FP16 parity were not acceptable?

### Day 7: Minimal C++ runtime (one call, correct output)

- **Learn.**
  - TensorRT 10 C++ API: runtime, engine, execution context, name-based tensors, `enqueueV3`.
  - Pinned host memory (`cudaMallocHost`) versus pageable memory, and why it matters for async copies.
- **Build.**
  - `runtime/`: load engine, allocate pinned input/output and device buffers,
    run one inference from a saved observation file, write the action chunk to disk.
  - GPU preprocessing kernel for image normalisation if the model needs it (your CUDA skill; verify against a CPU reference like in the RT-DETR project).
- **Measure.**
  - C++ output versus Python reference on the same observation (max abs diff).
  - Single-call latency with CUDA events, per stage.
- **Deliver.**
  - Working binary, `docs/day07-runtime.md`.
- **Checkpoint.**
  1. Draw the memory flow: where does each tensor live at each step?
  2. Which copies are async, and on which stream?
  3. What is the single-call latency compared with the Python baseline, and why is it different?

### Day 8: Streams and CUDA Graph capture

- **Learn.**
  - What a CUDA Graph removes (CPU launch overhead, gaps) and what it requires
    (static shapes and addresses, capture-safe calls).
  - Capturing `enqueueV3` into a graph **(verify supported pattern for the TensorRT version)**.
- **Build.**
  - Warm up, capture the forward pass into a graph, replay it each call.
  - Keep the non-graph path behind a flag so both can be benchmarked.
- **Measure.**
  - p50/p95/p99 with and without the graph over 500+ calls.
  - Nsight trace of both: launch rows and GPU gaps.
- **Deliver.**
  - `docs/day08-cuda-graph.md` with before/after table and trace screenshots.
- **Checkpoint.**
  1. How much did the graph help, and is it more than the noise?
  2. What constraints did graph capture impose on your code?
  3. Is the model large enough that launch overhead matters? What does the trace say?

### Day 9: Shared-memory protocol

- **Learn.**
  - POSIX shared memory (`shm_open`, `mmap`), memory ordering, and why a
    sequence counter ("seqlock"-style) or double buffer avoids torn reads.
  - Single-producer/single-consumer rules; who owns which field.
- **Build.**
  - `shm/protocol.h`: header-only layout shared by Python and C++:
    observation slot (image, qpos, timestamp, sequence id) and action slot
    (chunk, timestamp, sequence id, status).
  - A tiny Python writer and C++ reader (and vice versa) with a stress test
    that detects torn or out-of-order reads.
- **Measure.**
  - Round-trip latency of an empty request/response; torn-read count over millions of iterations (must be zero).
- **Deliver.**
  - Protocol spec in `docs/day09-shm.md` (layout, ownership, publication order).
- **Checkpoint.**
  1. State the publication order (which write is the commit point) and why it is safe.
  2. What happens if the reader is slow? If the writer is slow?
  3. How would the protocol change if the server crashed and restarted?

### Day 10: Async loop wired to the simulator

- **Learn.**
  - Chunk handoff: when a new chunk arrives mid-execution, how to switch or blend (temporal ensembling) without a jump.
  - Staleness: using sequence ids and timestamps to know which observation a chunk was computed from.
- **Build.**
  - Simulator process: fixed-rate loop writing observations, consuming actions
    from the active chunk, stepping MuJoCo.
  - C++ server: poll observation slot, run preprocess + TensorRT, publish chunk.
  - Run the same seeded 10 episodes as the Day 1 baseline.
- **Measure.**
  - Task success rate (must match the baseline within sampling noise; if it
    does not, treat that as a bug until proven otherwise).
  - End-to-end observation-to-action latency distribution.
  - A second `nsys` trace: Python dispatch gaps gone, tail compressed.
- **Deliver.**
  - `docs/day10-async.md` with the Week 2 before/after table and both traces.
- **Checkpoint.**
  1. Does success match the baseline? If not, where is the discrepancy (parity, timing, handoff)?
  2. What is p99 observation-to-action latency now versus Week 1?
  3. What is the worst thing that can happen if the server stalls for 100 ms right now? (That is Week 3's job.)

### Week 2 exit criteria

- [ ] FP16 engine with logged parity.
- [ ] C++ runtime with pinned buffers, streams, CUDA Graph.
- [ ] Shared-memory protocol tested (zero torn reads).
- [ ] Closed-loop success matches baseline on the same seeds.
- [ ] Second Nsight trace and before/after table.

---

## 8. Week 3: Safety, black box, write-up

Theme: **make the system fail safely and explain itself, then tell the story.**

### Day 11: Safety shield

- **Learn.** Failure taxonomy: deadline miss, stale chunk, out-of-range joints,
  excessive per-tick jump, NaN/inf, action-variance spike.
- **Build.** Deterministic C++ shield on the control side: joint position
  limits, per-tick delta clamps, inference-timeout watchdog, hold-last-safe behaviour.
- **Measure.** Unit tests for each rule with synthetic inputs; false-trigger rate on clean runs (target: zero).
- **Deliver.** `docs/day11-safety.md` listing every rule, threshold and rationale.
- **Checkpoint.** For each rule: what hazard does it cover, and what does it cost in false positives?

### Day 12: Fault injection

- **Build.** Injectors for 100 ms stalls, dropped observation frames, corrupted
  (NaN) outputs, and a killed server.
- **Measure.** For each fault: does the shield trigger, how fast, what does the arm do, does the system recover?
- **Deliver.** Fault matrix table (fault x detected x time-to-safe-state x recovered) plus videos.
- **Checkpoint.** Which fault was hardest to handle, and what would you change?

### Day 13: Black-box recorder (MCAP)

- **Learn.** MCAP structure (channels, schemas, messages, chunks); ring-buffer design.
- **Build.** Ring buffer holding the last N seconds of observations, actions and
  diagnostics; on any shield trigger, write the surrounding window to an `.mcap`
  file **(verify the C++ library API)**.
- **Measure.** Recorder overhead on the control loop (must not threaten deadlines); file correctness.
- **Deliver.** Replay a triggered window in Foxglove or Rerun; screenshot in the docs.
- **Checkpoint.** Can someone who was not there reconstruct what happened from the file alone?

### Day 14: Final benchmark and write-up

- **Build.** One script that regenerates the final tables from scratch.
- **Measure.** Full before/after: per-stage and end-to-end p50/p95/p99, success
  rate, GPU utilisation, with clean (un-profiled) runs for headline numbers.
- **Deliver.** README rewrite: problem, architecture diagram, results, findings,
  honest limitations. Draft the blog/LinkedIn post.
- **Checkpoint.** Every number in the write-up traces to a file in `results/`.

### Day 15: Story, rehearsal and stretch

- **Do.** Write a one-page "how I would explain this in an interview" (problem,
  design choices and trade-offs, three numbers, three things that went wrong,
  what is not done). Rehearse out loud.
- **Stretch (pick at most one).**
  - SmolVLA feasibility study: what in its loop breaks the single-pass assumption?
  - INT8 or FP8 with calibration and parity study (check the GPU supports it).
  - A scoped upstream PR to LeRobot (export utility or an async-latency fix found along the way).

### Buffer days

Two buffer days per week are implicit in the schedule (the plan is 15 working
days over roughly 3 calendar weeks). Use them for overruns, rereading, or
rebuilding a broken environment. Do not use them to add scope.

### Week 3 exit criteria

- [ ] Safety rules tested with fault injection; fault matrix complete.
- [ ] MCAP window replayable in a viewer.
- [ ] Final tables reproducible from one script.
- [ ] README and post written; interview page written.

---

## 9. Risk register

| Risk | Likelihood | Mitigation |
| --- | --- | --- |
| MuJoCo headless rendering fails | Medium | Try EGL, then OSMesa; run baseline on the Linux box; record exact env vars |
| ACT export to ONNX hits unsupported ops or dynamic control flow | Medium | Fixed shapes; export the inner model separately from pre/post-processing; read the error and the ONNX opset notes before patching |
| FP16 parity worse than expected | Low-Medium | Layer-wise comparison; keep sensitive layers FP32; fall back to FP32 engine and report honestly |
| Closed-loop success drops after optimisation | Medium | Treat as bug; bisect by swapping one component back to the Python path at a time |
| CUDA Graph capture fails | Medium | Fix static shapes and addresses; capture only the forward pass; keep non-graph path as fallback |
| Shared-memory torn reads | Medium | Sequence counters + stress test; one writer per field |
| GPU box cost or loss | Low | Script setup; copy results out each session; delete box at session end |
| Scope creep (SmolVLA, INT8, extra sims) | High | Non-goals list; stretch items only after Day 14 |
| Learner falls behind | Medium | Buffer days; never skip a checkpoint; shrink deliverables, not understanding |

---

## 10. Daily working rhythm

1. **Start (10 min).** Reread yesterday's note and checkpoint answers.
2. **Learn (30-60 min).** Read only what the day needs; take notes in your words.
3. **Build (main block).** Small commits. Run things; do not just write them.
4. **Measure (30-60 min).** Numbers go into the day's note immediately.
5. **Write (20 min).** Update the README log row and the day note, answer the checkpoint questions.
6. **Push.** Commit and push at the end of every working session.

If you cannot explain a result, it is not finished. Ask for the explanation
before moving on; the rule of this project is understanding first.

---

## 11. Reading list (in order of when you need it)

- ACT paper: "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware" (Zhao et al.): architecture figure, action chunking, temporal ensembling.
- LeRobot repository and docs: ACT policy implementation, evaluation script, model card.
- MuJoCo documentation: simulation step, timestep versus control rate.
- ONNX operator and export docs for your PyTorch version.
- TensorRT developer guide: engine building, execution contexts, CUDA Graph notes, precision.
- CUDA programming guide: streams, events, pinned memory, CUDA Graphs.
- Nsight Systems user guide: CLI options, NVTX, reading the timeline.
- POSIX `shm_open`/`mmap` man pages; C++ memory model (acquire/release) primer.
- MCAP specification and C++ library docs; Foxglove or Rerun quick-start.

---

## 12. Interview story skeleton (fill in as you go)

- **Problem.** A robot policy must act at a fixed rate; Python inference has
  unpredictable latency that can break closed-loop behaviour.
- **What I measured.** Baseline p50/p95/p99 per stage, where the GPU idled, how
  success degrades with injected stalls.
- **What I built.** TensorRT FP16 engine with parity; C++ runtime with pinned
  memory, streams and CUDA Graph; two-process shared-memory architecture;
  deterministic safety shield; MCAP black box.
- **Evidence.** Before/after tables and Nsight timelines.
- **What went wrong and how I found out.** (Fill from the day notes.)
- **What I did not do.** No real hardware, no training, no INT8 unless done, simulation only.

---

## 13. Progress tracker

| Day | Topic | Status | Note |
| --- | --- | --- | --- |
| 1 | Environment + headless baseline | todo | |
| 2 | NVTX instrumentation | todo | |
| 3 | Nsight trace | todo | |
| 4 | Latency failure mode | todo | |
| 5 | Baseline spec + ONNX | todo | |
| 6 | TensorRT engine + parity | todo | |
| 7 | Minimal C++ runtime | todo | |
| 8 | Streams + CUDA Graph | todo | |
| 9 | Shared-memory protocol | todo | |
| 10 | Async loop + sim | todo | |
| 11 | Safety shield | todo | |
| 12 | Fault injection | todo | |
| 13 | MCAP recorder | todo | |
| 14 | Final benchmark + write-up | todo | |
| 15 | Story + stretch | todo | |
