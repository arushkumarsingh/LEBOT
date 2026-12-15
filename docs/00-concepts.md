# 00. Concepts: what are we actually building?

Read this once, slowly. Everything later hangs off these ideas.

## 1. The control loop (you already know this one)

A robot runs a fixed-rate loop, like a DSP pipeline with a hard sample clock:

    every 20 ms (50 Hz):
        read sensors  ->  decide an action  ->  send it to the motors

Miss the 20 ms tick and the arm doesn't get its command on time. That is a
deadline, not just "slow".

## 2. What is a policy?

A **policy** is a function: `observation -> action`.

- observation: camera image (480x640 RGB) + joint positions (14 numbers for the
  two ALOHA arms, 7 per arm).
- action: the target joint positions to move to next.

A neural network trained from human demonstrations (imitation learning) plays
this role. Nobody hand-wrote the rules; it learned "when the scene looks like
this, move like that" from recorded demos. Training is already done for us:
we download the checkpoint and only care about **inference**.

## 3. Why ACT outputs a chunk

ACT (Action Chunking with Transformers) does not predict one action per call.
One forward pass returns **100 future actions** (a chunk, shape 100 x 14).

Why that helps:
- The model runs once per 100 control ticks instead of every tick, so its
  latency is spread over many ticks.
- Chunks are smoother than one-step predictions, which jitter.

The catch: while the model is computing the next chunk, the robot keeps
executing the old one. If inference is slower than expected, the old chunk runs
out or gets stale. That is the failure mode we will reproduce in Week 1 (Day 4)
and fix in Weeks 2-3 with an async server and a watchdog.

## 4. Where the time goes (the thing we will measure)

For one policy call, the stages are:

1. `obs_preprocess`: resize/normalise the image (CPU)
2. `h2d_transfer`: copy to the GPU (host to device)
3. `policy_forward`: the network itself
4. `d2h_and_env_step`: copy actions back, step the simulator

Your CUDA background applies directly: stage 2 is `cudaMemcpy` and stage 3 is
kernel launches. The interesting questions are how much of the wall clock is
real GPU work versus Python overhead and idle gaps between kernels.

## 5. Why two processes?

On a real robot the controller (hard real-time, deterministic) and the model
server (GPU, variable latency) are separate programs. The simulator plays the
controller and our C++ server plays the model. They talk through shared
memory: no JSON, no HTTP, no Python GIL in the path.

## Checkpoint questions (answer these before Day 1 ends)

1. What is the shape of one action chunk, and why not predict one action?
2. If the control rate is 50 Hz and the model takes 60 ms, what happens?
3. Which of the four stages is likely cheapest, and which one do you expect to
   dominate? (Write your guess down, then compare with the measurements.)
