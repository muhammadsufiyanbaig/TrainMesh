# TrainMesh: Masterplan

> Build blueprint and status record for TrainMesh, derived from `TrainMesh_Project_Proposal.docx` (26 Nov 2026).
> **v3 (6 Dec 2026):** the library code is complete and the full test suite passes (273/273 on 6 Dec; 284 tests after the benchmark extras).
> What remains is evaluation and communication: a real-cluster run, benchmarks, the final report and the presentation.
> Target: everything finished before lab-exam week (around 28 Dec 2026).

| | |
|---|---|
| Course | Parallel and Distributed Computing (BSDS-6-A, SMIU). Instructor: Amjad Ali |
| Team | Muhammad Sufiyan Baig (BDA-24S-001), Muhammad Ehsan (BDA-24S-028), Sumair Uddin Siddiqui (BDA-24S-017), Abdul Moez (BDA-24S-031) |
| Deliverables | PyPI-ready package, documentation, benchmarks with graphs, final report, presentation (PPT) with live demo |
| Version | v3, 6 Dec 2026 (code complete; scope finalised; schedule re-planned for the remaining deliverables) |
| Detailed build plan | `docs/superpowers/plans/2026-12-05-trainmesh-must-tier.md` (Tasks 1–18) |

---

## 0. Status at a glance (6 Dec 2026)

| Area | Status | Evidence |
|---|---|---|
| Core library (Must tier M1–M10) | ✅ Done | Every module reviewed; the full suite passes on the dev machine |
| Load balancing (S2) | ✅ Done | Live check: a slowed worker got batch 8 vs 24, and results matched 1 worker |
| Async parameter server (S5) | ✅ Done | Live check: loss 1.03 → 0.34; the staleness drop works; a straggler run completes |
| Auto-restart from checkpoint (S1-lite) | ✅ Done | Live check: a killed worker gives a restart from step 4 with 2 workers, and the result matches 1 worker |
| Tests | ✅ 273 passed on the last full run; 284 collected after Task 20 (its new tests passed separately, 17/17) | `python -m pytest -q`, 6 Dec 2026 |
| Package | ✅ Built | `dist/trainmesh-0.1.0` wheel + sdist; `twine check` PASSED |
| Emulated cluster for one-machine benchmarks (S6-lite) | ✅ Done | Fixed threads per worker + per-node bandwidth/latency emulation. Live check at 1 Gbps: ring 48 ms vs PS 68 ms per step at N=4, matching theory |
| Real-cluster run (2–4 PCs) | ⏳ Not started | Needs lab PCs, the firewall rule and a wired LAN (§17). Only the live demo strictly needs it now |
| Benchmarks + graphs | ✅ Done (6 Dec, emulated cluster, one machine) | Results in `benchmarks/results/*.json`, figures in `report/figures/` (key numbers below) |
| Final report | 🔄 Draft done (33 pages, with a what/why/how walkthrough for each process; fact-checked) | `report/TrainMesh_Final_Report.docx`; team fills 3 yellow placeholders, updates the TOC in Word, checks citations |
| Presentation (PPT) + demo | 🔄 Deck built (36 slides, a what/why/how slide for each process, speaker notes), visually checked; backup demo video pending | `presentation/TrainMesh_Presentation.pptx`, `presentation/demo-script.md` |
| PyPI release | ✅ Published 12 Dec 2026 | `pip install trainmesh`, https://pypi.org/project/trainmesh/ (0.1.0, wheel + sdist) |

**Key benchmark results** (6 Dec 2026). Setup: emulated cluster on one Ryzen 7 PRO 6850U, 2 threads per worker, all with G = 256.

| Experiment | Result |
|---|---|
| CIFAR CNN, emulated 1 Gbps: speedup at N = 2 / 3 / 4 | ring 1.50 / 2.01 / **2.44×**; PS 1.63 / 2.02 / 2.38×; async PS 1.60 / 2.15 / **2.54×** (efficiency 59–81%) |
| Correctness | All sync runs (ring and PS, N = 1–4, 60 steps) ended at the same loss, 2.279189, agreeing to float32 rounding |
| Accuracy, CIFAR CNN, 5 epochs, SGD + momentum | 1 worker: **60.1%** in 406 s. 4 workers: **60.3%** in **185 s** (2.2× less time). The small loss difference over 975 steps comes from float32 summation order, not the method |
| MNIST MLP, emulated 100 Mbps (comm-bound) | Speedup < 1: communication is 97–99% of compute-plus-communication time in every multi-worker run (79–96% of full step time; the rest is data loading). PS step time grows 250 → 289 → 411 ms (N = 1 / 2 / 4) while ring stays 88 → 136 → 160 ms, so the PS bottleneck is visible and ring is 2.6× faster than PS at N = 4 |
| Straggler (3 workers; one given an extra delay of 3× its compute time, so about 4× slower) | 264 ms per step with load balancing vs 712 ms without (2.7×). The balanced split was [29, 116, 111] samples |
| Fault tolerance (MNIST MLP, 3 workers) | A worker was killed at step 4; training auto-restarted from the step-4 checkpoint with 2 workers and finished all 60 steps |
| Karp–Flatt serial fraction (CNN, ring) | Falls 0.33 → 0.25 → 0.21 (N = 2 / 3 / 4) because the absolute overhead T(N) − T(1)/N stays about 63–66 ms. That overhead is compute inefficiency (about 52 → 37 ms) plus communication (about 17 → 41 ms); at N = 4 communication is the larger part |

**How the code was built.** The code was implemented by AI coding agents (Claude), task by task from the build plan. Each task went through an independent review, and several had fix rounds. The plan, the reviews and every design ruling are recorded in the build ledger (Appendix C).

**Consequence for the team:** every member must read and understand the modules they will present. The viva will ask each person about their own part (§11, §14).

---

## 1. Vision

TrainMesh lets a developer train a normal PyTorch model on several ordinary computers on a local network with a few lines of code.
- The main machine runs a coordinator; every other machine runs one command (`trainmesh join <ip>:29500`).
- TrainMesh handles discovery, authentication, data sharding, gradient synchronization, stragglers and worker failures.
- The distributed algorithms (parameter server, ring all-reduce, async parameter server) are implemented by the project, not borrowed from `torch.distributed`, because demonstrating them is the point of the course project.

## 2. Goals and non-goals

**Goals** (status)
- G1. Train a PyTorch model on 1 to 4 machines with no manual ranks, environment variables or IP juggling. ✅ Built; the real-cluster run is pending.
- G2. Implement data parallelism with a parameter server (sync and async) and ring all-reduce. ✅
- G3. Produce the same result as single-machine training when synchronous. ✅ Verified by tests: N workers vs 1 worker agree within 1e-5.
- G4. Handle slow workers (load balancing) and worker failures (auto-restart from checkpoint). ✅
- G5. Measure speedup, efficiency and communication overhead honestly, including cases where distribution does not help. ⏳ Harness ready.
- G6. Ship an installable package with docs and examples. ✅ Wheel built; README complete.

**Non-goals** (stated explicitly so they read as decisions, not oversights)
- Coordinator fault tolerance. The coordinator is a single point of failure; it is mitigated by on-disk checkpoints and resume.
- In-place worker recovery without restarting the job (full S1). Replaced by auto-restart from checkpoint (D13).
- Model parallelism, frameworks other than PyTorch, GPU-specific transports (NCCL).
- Untrusted or internet-facing networks, TLS. Trusted LAN only.

## 3. Scope tiers (final)

The scope was finalised on 5–6 Dec 2026. The core is unchanged. The Should tier was reduced to the three features with the most PDC-concept value for the time: stragglers, sync vs async, and fault tolerance.

| Tier | ID | Feature | Status |
|---|---|---|---|
| **Must** | M1 | Local simulation mode (N worker processes on one machine) | ✅ Done |
| | M2 | Coordinator + `trainmesh join` CLI with mutual token authentication | ✅ Done |
| | M3 | Worker registration, heartbeats, failure detection | ✅ Done |
| | M4 | Job shipping: model, loss, optimizer factory, dataset | ✅ Done |
| | M5 | Disjoint per-step data sharding from a seeded global permutation | ✅ Done |
| | M6 | Synchronous parameter server | ✅ Done |
| | M7 | Synchronous ring all-reduce | ✅ Done |
| | M8 | Checkpoints (periodic + epoch end + final) and resume | ✅ Done |
| | M9 | Metrics log (JSONL), benchmark scripts, graphs | ✅ Done (runs pending) |
| | M10 | Packaging, README, examples | ✅ Done (published on PyPI 12 Dec 2026) |
| **Should** | S1 | Fault tolerance: **S1-lite** auto-restart from the last checkpoint with fewer workers | ✅ Done (lite) |
| | S2 | Load balancing from a startup speed profile | ✅ Done |
| | S3 | Live terminal dashboard | ❌ Dropped (future work) |
| | S4 | fp16 gradient compression | ❌ Dropped (future work) |
| | S5 | Asynchronous parameter server with a staleness bound | ✅ Done |
| | S6 | Network emulation in sim mode: **S6-lite**, per-node egress bandwidth and latency via env vars | ✅ Done (revived 6 Dec for one-machine benchmarks) |
| **Could** | C1–C3 | Top-k compression, dynamic re-balancing, late join | ❌ Dropped (future work) |
| **Won't** | | Model parallelism, TensorFlow/scikit-learn, web dashboard, TLS, Docker/cloud | Future scope |

**What the dropped items mean in practice:**
- `compression="fp16"` and `compression="topk"` raise `NotImplementedError`, naming the tier.
- There is no live dashboard: progress is shown in console logs, and `metrics.jsonl` feeds the graphs.
- There is no bandwidth sweep.

## 4. Architecture

```
                 +--------------------- Coordinator (main machine) ----------------------+
 user script --> | Trainer.fit()   Registry + heartbeats   Planner (b_i, offsets, ring)   |
                 | Parameter server (sync/async)   Checkpoint store   Metrics (JSONL)    |
                 +-----------^----------------------^----------------------^-------------+
           control plane     |                      |                      |   (TCP 29500)
                 +-----------+------+    +----------+-------+    +---------+--------+
                 |    Worker 0      |--->|    Worker 1      |--->|    Worker 2      |---+
                 |  model replica   |    |  model replica   |    |  model replica   |   |
                 +------------------+    +------------------+    +------------------+   |
                          ^                  data plane: ring, peer-to-peer (TCP 29501) |
                          +-------------------------------------------------------------+
```

**Two planes**
- **Control plane:** one persistent TCP connection per worker to the coordinator. It carries the handshake, job spec, plans, heartbeats, metrics, checkpoints, and gradients and parameters in PS mode.
- **Data plane (ring mode only):** each worker connects to its right-hand neighbour. Gradients never pass through the coordinator.

**Process and thread model**
- **Coordinator:** a single `asyncio` event loop. All CPU-heavy work runs in `run_in_executor`, so heartbeat handling is never starved:
  - optimizer construction;
  - optimizer steps;
  - `torch.save`;
  - job pickling.
  - A blocked loop would make the heartbeat monitor wrongly declare healthy workers dead (see D19).
- **Worker:** the main thread runs the training loop. A background thread (`AsyncRunner`) runs an `asyncio` loop for the control connection, heartbeats and ring I/O.

**Training flow**
1. Workers connect and authenticate (mutual HMAC, D11).
2. The coordinator ships the job spec (cloudpickle, only after auth).
3. Each worker builds its dataset locally, profiles its own throughput (S2), and reports both in READY.
4. The coordinator checks dataset lengths and computes the plan: ranks, batch split `b_i`, offsets, ring peers. It then sends PLAN and the initial weights.
5. Each step runs according to the mode:
   - **ring:** gradients are summed by ring all-reduce and every replica steps;
   - **sync PS:** the coordinator sums the gradients, steps, and sends the new parameters back;
   - **async PS:** each push is applied immediately.
6. Rank 0 sends checkpoints on a schedule both sides compute (D16). The coordinator saves them atomically and keeps the last 2.
7. After the last step the coordinator broadcasts DONE and returns the trained model.

## 5. Key design decisions

Each decision states what was chosen and why. D1–D12 come from the original plan, updated to match the built code. D13–D20 were added during the build.

| ID | Decision | Why |
|---|---|---|
| D1 | **Custom asyncio TCP with length-prefixed frames, not gRPC.** | Gradients exceed gRPC's 4 MB default message limit. A hand-written protocol shows message passing explicitly, which is a graded concept. |
| D2 | **No pickle on the hot path.** Gradients and params travel as one contiguous fp32 buffer of raw bytes. Payload lengths are counted in bytes (`memoryview.cast("B")`). | One message per step; no pickle cost or code-execution risk. A non-byte memoryview once miscounted its length and corrupted the stream, which the byte count prevents. |
| D3 | **Job spec shipped once with cloudpickle, only after mutual authentication.** User modules, including custom Dataset classes, are pickled by value. A lock protects cloudpickle's global registry. | Workers run only `join`, so the code must come from the coordinator. Unpickling runs code, so the coordinator must be authenticated first (D11). |
| D4 | **Data stays local; only indices travel.** Workers report `len(dataset)`, and any mismatch aborts the job. | Streaming samples would saturate the network. |
| D5 | **Fixed global batch `G`, sharded per step.** Step `t` covers `P[t*G:(t+1)*G]` of a seeded per-epoch permutation; worker `i` takes `[offset_i, offset_i + b_i)`. | All workers run the same number of steps, so no worker runs out of data and blocks all-reduce. Load balancing is simply a choice of `b_i`. Restarting with fewer workers keeps the same math. |
| D6 | **Exact gradient averaging.** Each worker scales its local mean gradient by `b_i / G`, and the scaled gradients are summed. | This equals the single-machine gradient over `G` samples. A plain average is biased when the `b_i` differ. |
| D7 | **Replica consistency.** Initial weights are broadcast, and ring all-gather copies reduced chunks verbatim. BatchNorm buffers in checkpoints and the final model come from rank 0's state. | Replicas stay bit-identical. The per-checkpoint buffer broadcast from the original plan was not needed. |
| D8 | **Generation numbers are kept in the protocol, but recovery is by restart (D13), not an in-place re-plan.** | Restarting from a checkpoint reuses tested code paths. In-place re-planning (full S1) is future work. |
| D9 | **The coordinator is a single point of failure (accepted).** Resume with `fit(resume="runs/<run dir>")`. | Coordinator failover needs consensus, which is out of scope. |
| D10 | **Compression is not implemented.** fp16 and top-k raise `NotImplementedError`. | Dropped in the scope decision (§3). The design notes still apply if they are added later: fp16 on the wire with fp32 accumulation, and top-k in PS mode only. |
| D11 | **Mutual HMAC-SHA256 authentication, with domain separation.** | The worker unpickles the coordinator's job, so a fake coordinator would mean remote code execution. One-way auth is not enough. The 64 KiB payload cap (headers up to 1 MiB) stops an unauthenticated peer from forcing a 4 GiB allocation. Ring peers use a lighter check: PEER_HELLO is one-way with no nonce, so it can be replayed. That is acceptable only on a trusted LAN. |
| D12 | **CPU first. Workers pick their device with `trainmesh join --device`.** `Trainer(device=...)` is reserved and currently unused. The returned model is on CPU. | Lab PCs are assumed to have no GPU. |
| D13 | **S1-lite auto-restart.** `fit(max_restarts=K)` restarts from the latest checkpoint with one fewer worker, but only if training had started in the failed attempt (at least one `step` event). | Fixed `G` makes a restart with fewer workers mathematically equivalent (verified to 3e-8). Startup failures such as a join timeout or a dataset error are deterministic, so retrying them would only shrink the cluster for nothing. |
| D14 | **Load balancing (S2).** Each worker profiles its own throughput at startup (10 steps on a scratch model copy); the coordinator sets `b_i ∝ throughput`. If any worker lacks a valid profile, the split is equal. | Slow machines get a smaller per-step batch, so nobody waits at the sync barrier. The math stays exact because of D6. |
| D15 | **Async PS (S5).** Workers push local-mean gradients (no `b_i/G` scaling). The coordinator applies each push as one optimizer step under a lock and replies with fresh parameters. A push is dropped if `server_version − worker_version > max_staleness` (default 4). In async mode a finished worker waits for DONE up to `job_timeout`, not `step_timeout`. | No barrier, so stragglers don't block. Staleness stays bounded. A fast worker must not time out while a straggler finishes; this bug was found and fixed. |
| D16 | **Checkpoint schedule:** every `checkpoint_every` steps, at every epoch end, and at the final step. Worker and coordinator compute it identically. | The schedules must match, or PS mode deadlocks waiting for a checkpoint that never comes. |
| D17 | **Straggler simulation (`--slowdown F`, testing only):** the delay is F × the median of recent compute times, and the first step is not delayed. | The original "F × this step's compute" blew up on noisy or cold steps (one spike × 100 > the step timeout). |
| D18 | **Loopback and LAN workers cannot be mixed in one job.** | A worker joined via 127.0.0.1 would be advertised as loopback to remote ring peers. That fails with a confusing timeout, so it is rejected with a clear error. |
| D19 | **No blocking work on the coordinator's event loop.** | The first `torch.optim` call lazily imports `torch._dynamo`, which measured 2–4 s, enough to trip heartbeat liveness. |
| D20 | **Sim mode guards.** `fit()` refuses to run in a spawned child, and a watcher fails fast if a local worker process dies. | Without a `__main__` guard on Windows, each child re-ran `fit()` and the parent hung forever (a plan defect, found in review). |
| D21 | **Emulated cluster on one machine (S6-lite).** `fit(local_threads=N)` gives every worker the same number of threads. `TRAINMESH_NET_MBPS` / `TRAINMESH_NET_LATENCY_MS` throttle each process's egress through one per-node lock (models one NIC), with latency outside the lock. On Windows the process timer is raised to 1 ms. | Without fixed threads the 1-worker baseline was unfair. Without bandwidth limits, loopback hid the PS bottleneck. The 15.6 ms Windows timer tick reversed the ring/PS ordering until `timeBeginPeriod(1)`. Ingress is not modelled, so results are labelled an emulation. |

## 6. Public API (as built)

```python
import torch
import torch.nn as nn
from trainmesh import Trainer

def make_dataset():                       # runs on every worker
    from torchvision import datasets, transforms
    return datasets.MNIST("./data", train=True, download=True,
                          transform=transforms.ToTensor())

trainer = Trainer(
    model=Net(),                          # pickled by value to workers
    dataset=make_dataset,                 # callable (preferred) or a Dataset object
    loss_fn=nn.CrossEntropyLoss(),        # must use mean reduction
    optimizer=lambda params: torch.optim.SGD(params, lr=0.05, momentum=0.9),  # a FACTORY
    mode="sync",                          # "sync" | "async" (async requires strategy="ps")
    strategy="ring",                      # "ring" | "ps"
    epochs=3,
    global_batch_size=256,
    checkpoint_every=50,
    load_balance=True,                    # S2: speed-proportional batch split
    max_staleness=4,                      # S5: async only
)

if __name__ == "__main__":                # required on Windows (spawn)
    make_dataset()                        # pre-download once, before workers start
    # Real cluster: wait for 3 workers running `trainmesh join`; auto-restart once on failure
    model = trainer.fit(host="0.0.0.0", port=29500, token="lab-secret",
                        min_workers=3, max_restarts=1)
    # One machine (sim mode):
    # model = trainer.fit(local_workers=4)
```

**Other parameters**
- `Trainer`: `seed`, `max_steps`, `run_dir`, `heartbeat_interval`, `dead_after`, `step_timeout`, `ready_timeout`, `profile_steps`, `compression` (only `None` works), `device` (reserved).
- `fit()`: `resume`, `join_timeout`, `local_slowdowns`.

On every worker machine:

```powershell
trainmesh join 192.168.1.10:29500 --token lab-secret --persist
# options: --data-port 29501  --data-host 0.0.0.0  --device cpu|cuda  --connect-timeout 30  --slowdown F (testing)
# token can also come from the TRAINMESH_TOKEN environment variable
trainmesh version   # check that every machine has the same trainmesh / torch / python version
```

**Validation rules:**
- `mode="async"` requires `strategy="ps"`.
- `global_batch_size` must be at least the number of workers.
- Cluster mode requires a token.
- Workers on the coordinator's own machine must join via the LAN IP, not 127.0.0.1 (D18).

## 7. Wire protocol (as built)

**Frame layout** (big-endian): `| "TM" 2B | version 1B | type 1B | header_len 4B | payload_len 8B | header JSON | payload |`

| Type | Direction | Purpose |
|---|---|---|
| HELLO | W→C | Versions, hostname, data port, device, CPU count, `client_nonce` |
| CHALLENGE | C→W | 32-byte nonce |
| AUTH | W→C | `HMAC(token, "auth:" + nonce)` |
| WELCOME | C→W | `worker_id`, heartbeat interval, `server_mac = HMAC(token, "server:" + client_nonce)` |
| JOB_SPEC | C→W | cloudpickled job (sent only after mutual auth) |
| READY | W→C | Dataset length, measured throughput (S2) |
| PLAN | C→W | Generation, rank, peers, `batch_size`, `offset`, `G`, steps per epoch, start/total steps, seed, strategy, mode, checkpoint schedule, step timeout |
| PARAMS | C→W | Initial state (`kind: init`, with `version`), or step reply with fresh params (`kind: step`; async adds `version`, `applied`, `staleness`) |
| HEARTBEAT | W→C | Generation, step |
| METRICS | W→C | Step, loss, `b_i`, compute/comm/step ms (async adds staleness, applied) |
| GRAD_PUSH | W→C | Step, `version`, flat gradient |
| RING_CHUNK | W→W | Generation, step, phase, chunk index, chunk bytes |
| PEER_HELLO | W→W | Ring peer authentication: `HMAC(token, "peer:gen:rank")` |
| COMM_FAILURE | W→C | Ring peer closed or timed out |
| CKPT_STATE | W→C | Rank 0 model + optimizer state, sent on the D16 schedule (no request message) |
| ABORT / DONE / ERROR | C→W / both | Job aborted / finished / failure reason |

**Hardening:**
- Before authentication, frame payloads are capped at 64 KiB (headers at 1 MiB), and at most 64 handshakes can run at once.
- Ring peer authentication (PEER_HELLO) is one-way and has no nonce, so it can be replayed on the LAN. It is accepted under the trusted-LAN non-goal.
- State is loaded with `torch.load(weights_only=True)`.
- Every network wait is bounded by a timeout or a heartbeat liveness check.

## 8. Algorithms (as built)

**8.1 Synchronous step (worker):**
1. Slice the batch.
2. Forward/backward with mean loss.
3. `flat = grads × (b_i/G)`.
4. Then either ring all-reduce (sum) followed by an optimizer step, or a PS push that returns new parameters.
5. Report the metrics.

**8.2 Ring all-reduce:** reduce-scatter then all-gather, with N−1 steps each; send and receive run concurrently (`asyncio.gather`). Traffic per worker is `2(N−1)/N · L`, versus `N·L` at a parameter server. Verified exact, with no deadlock, for 4M elements over TCP: the test suite covers N=3, and a review probe also checked N=4.

**8.3 Parameter server:**
- **Sync:** sum all N pushes, take one optimizer step, broadcast the parameters.
- **Async:** as in D15. A staleness value is logged for each push.

**8.4 Load balancing:**
- **Profiling:** each worker does one untimed warm-up step, then times `profile_steps` steps at batch 32 on a deepcopy of the model.
- **Split:** `b_i` is computed by largest-remainder rounding of `G·r_i/Σr`, with every `b_i ≥ 1`.

**8.5 Failure handling (S1-lite):**
- **Detection:** a heartbeat is missing for more than `dead_after`, a peer reports COMM_FAILURE, or a socket hits EOF.
- **Abort:** the coordinator aborts the job and keeps the latest checkpoint. `TrainingAborted.last_checkpoint` points to it.
- **Restart:** if `max_restarts > 0` and training had started, `fit()` restarts from that checkpoint with one fewer worker. A `restart` event is logged.
- **Cluster mode:** survivors rejoin automatically when started with `--persist`.

**8.6 Sim mode:**
- `fit(local_workers=N)` spawns N processes on 127.0.0.1 with a free port and an auto-generated token.
- Each process gets `cores // N` threads.
- A watcher fails fast if a worker process dies, and the main guard is enforced (D20).
- Sim mode proves correctness; it does not measure real speedup.

## 9. Repository layout (as built)

```
pyproject.toml   README.md   LICENSE   .gitattributes   masterplan.md
src/trainmesh/
  __init__.py  __main__.py  _version.py  errors.py  config.py  cli.py
  protocol/     messages.py  framing.py  transport.py  auth.py
  coordinator/  registry.py  server.py  planner.py  param_server.py  checkpoint.py
  worker/       agent.py  control.py  comm.py  loop.py  ring.py  peers.py  profile.py  runtime.py
  training/     trainer.py  jobspec.py  sampler.py  gradients.py
  monitor/      metrics.py
  sim/          local.py
tests/          284 tests (unit + `integration` marker)
benchmarks/     models.py  analysis.py  run_benchmark.py  plot_results.py
examples/       mnist_sim.py  mnist_cluster.py  cifar_cluster.py
docs/superpowers/plans/   implementation plan (Tasks 1–18)
dist/           trainmesh-0.1.0 wheel + sdist
report/         (to create) final report, figures/, lessons-log.md
presentation/   (to create) slide deck, demo-script.md, backup demo video
```

- **Core dependencies:** `torch>=2.1`, `numpy>=1.24`, `cloudpickle>=2.2`.
- **Extras:** `bench` (torchvision, matplotlib) and `dev` (pytest, build, twine).
- **Dev venv:** `C:\Users\I-TECH\.venvs\trainmesh`, kept outside OneDrive so the ~1 GB of torch files don't sync.

## 10. Remaining schedule

Code finished on Sat 6 Dec, about two weeks ahead of the original Phase 3 date. **The dates below are proposed; adjust them to the team's calendar.** All four members also have other December projects.

| Phase | Proposed dates | Work | Exit criteria |
|---|---|---|---|
| **A. Real-cluster smoke test** | by Thu 10 Dec | 2 lab PCs on wired LAN: same versions (`trainmesh version`), firewall rule (§17), `trainmesh join --persist`. Run sync ring, sync PS and async PS for a few steps. | Training finishes on 2 real machines; any lab blockers (admin rights, Wi-Fi only) are known early |
| **B. Benchmarks** | by Sun 13 Dec | Run on this machine as an emulated cluster (D21): 1–4 workers × {ring, ps, ps-async}. B1 = MNIST MLP, B2 = CIFAR CNN. Straggler with and without load balancing. One kill-and-restart run. Then `plot_results`. A real-LAN data point is a bonus if lab PCs become available. | `benchmarks/results/*.json` plus figures F5–F10 in `report/figures/` |
| **C. Report** | Ch. 1–6 by Wed 16 Dec; Ch. 7–9 by Sat 19 Dec | Chapters 1–6 can start now; Chapter 7 needs Phase B numbers | Complete draft, references checked |
| **D. Presentation** | Slides by Sat 19 Dec; rehearsal by Tue 22 Dec | Slides 1–11 and 14–16 can start now; record the backup demo video after Phase A | Deck final; one timed rehearsal with the live demo |
| **E. Study the code** | in parallel, by Sat 19 Dec | Each member reads and runs their own modules (§11) | Each member can explain their part without notes |
| Buffer | Wed 23 – Sun 27 Dec | Slip absorption | n/a |

## 11. Ownership (for the report and viva)

The code is written, but each member must still own a part: they explain it in the viva and write its report section.

| Area | Modules | Report / slides | Owner |
|---|---|---|---|
| Comms + coordinator | `protocol/*`, `coordinator/registry.py`, `coordinator/server.py`, `cli.py` | Ch. 3 (design), slides 5, 9 | Suggested: Sufiyan |
| Distributed algorithms | `worker/ring.py`, `worker/peers.py`, `coordinator/param_server.py`, async PS loop | Ch. 2, 5, slides 6, 8 | TBD |
| Training engine | `training/*`, `worker/loop.py`, `worker/agent.py`, `worker/profile.py`, `sim/local.py` | Ch. 4, slides 7, 10, demo | TBD |
| Evaluation + release | `benchmarks/*`, `monitor/metrics.py`, README, packaging | Ch. 6–7, slides 12–13 | TBD |

**Study tip:** the build ledger and review notes explain why each module looks the way it does, and list the bugs found and fixed (Appendix C). These make good viva material.

## 12. Testing (as built)

- **Suite:** 284 tests. The last full run (273 tests, before Task 20) passed in about 103 s; the Task 20 tests passed separately.
  - All tests: `python -m pytest -q`.
  - Unit tests only: `-m "not integration"`.
  - Multi-process tests only: `-m integration`.
- **Core proofs:**
  - The weighted gradient sum equals the full-batch gradient (max error 1.7e-8).
  - 1 vs 4 workers, including uneven batches, give the same parameters (within 1e-5).
  - Ring all-reduce is exact for N = 1–5 and buffer lengths not divisible by N, including 4M elements over TCP.
  - Resume equals a straight run.
  - A restart with fewer workers equals a 1-worker run.
- **Robustness tests:**
  - wrong token, version mismatch, coordinator impersonation;
  - surplus workers; silent workers; disconnects;
  - dataset length mismatch; `G` < workers;
  - unguarded sim script; a worker killed mid-run;
  - async straggler; async DONE wait past the step timeout.
- **Not yet tested:** a real multi-machine LAN run (Phase A).

## 13. Evaluation and benchmarks

**Setup:**
- Use the same `G` for every worker count.
- Run 20 warm-up steps, then the timed steps, with 3 repeats.
- **One-machine emulated cluster (D21):**
  - use `--threads-per-worker 2`, so up to 4 workers fit on the 8 physical cores;
  - use `--net-mbps 1000` (gigabit LAN) or `--net-mbps 100` (to show the PS bottleneck).
  - The report must state that this is an emulation.
- **On a real LAN:** use wired Ethernet and record the link speed.

**Commands:**
```powershell
# smoke (one machine, no download):
python -m benchmarks.run_benchmark --model synthetic --local --workers 1 2 --strategies ring ps ps-async --steps 30 --warmup 5 --repeats 1 --out benchmarks/results/smoke.json
# emulated cluster on one machine (main results):
python -m benchmarks.run_benchmark --model cnn --local --workers 1 2 3 4 --strategies ring ps ps-async --threads-per-worker 2 --net-mbps 1000 --steps 60 --warmup 10 --repeats 1 --eval --out benchmarks/results/cnn-1g.json
# real cluster (workers run `trainmesh join <ip>:29500 --token T --persist`):
python -m benchmarks.run_benchmark --model cnn --host 0.0.0.0 --token T --workers 1 2 3 4 --strategies ring ps ps-async --eval --out benchmarks/results/cnn.json
# straggler (sim): --straggler 3.0, with and without --no-load-balance
python -m benchmarks.plot_results benchmarks/results/cnn.json --out report/figures
```

| Metric | How |
|---|---|
| Step time, speedup `T(1)/T(N)`, efficiency `S/N` | Median step time from `metrics.jsonl` |
| Communication overhead | `comm_ms / (compute_ms + comm_ms)` |
| Karp–Flatt serial fraction | `e = (1/S − 1/N) / (1 − 1/N)` |
| Accuracy | `--eval` on the test set vs 1 worker |
| Strategy comparison | ring vs ps vs ps-async |
| Straggler | Step time with vs without load balancing (`--straggler`) |
| Fault tolerance | Kill one worker during a `max_restarts=1` run: steps lost, restart time, final accuracy |

**Models:**
- **B1, MNIST MLP:** communication-bound. Expect little or negative speedup.
- **B2, CIFAR CNN:** conv-heavy with few parameters. Expect real speedup on gigabit Ethernet.

These are estimates; report whatever is measured.

## 14. Risks (updated)

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **Team members can't explain AI-built code in the viva** | High | High | Phase E study time; each member owns modules (§11); use the ledger and review notes as study material |
| **No real-cluster run yet** (lab network, admin rights, firewall) | Medium | High | Phase A first; PS mode needs only the coordinator port; backup cluster = team laptops on one router (not a phone hotspot) |
| No speedup on the lab network | High | Medium | Wired LAN; FLOPs-heavy B2 model; report honestly with Karp–Flatt |
| Schedule (December deadlines, finals around 4 Jan) | High | High | Code is already done; report and slides can start now |
| Version mismatch across machines | Medium | Medium | The handshake rejects mismatches; check with `trainmesh version` |
| Live demo fails on lab Wi-Fi | Medium | High | Backup video; sim-mode demo needs no network |

## 15. Final report plan

**Format:** Word (`.docx`) unless the instructor gives a template; about 20 pages; IEEE citations (assumed, §19). Figures are 300-dpi PNGs in `report/figures/`, shared with the slides.

| # | Chapter | Content | Can start |
|---|---|---|---|
| — | Abstract | Problem, approach, key numbers | After Phase B |
| 1 | Introduction | Problem (idle machines, setup burden), objectives, scope, contributions | Now |
| 2 | Background | Data parallelism; parameter server (DistBelief, Li et al.); ring all-reduce (Patarasuk & Yuan, Horovod); DDP; Ray; sync vs async (Hogwild!, SSP) | Now |
| 3 | System design | Architecture, two planes, thread model, D1–D20, protocol summary | Now |
| 4 | Implementation | Trainer API, sampler, exact averaging, ring, PS sync/async, load balancing, mutual auth, auto-restart, sim mode | Now |
| 5 | PDC concepts applied | Concept → where it lives in TrainMesh → evidence (test or graph) | Now |
| 6 | Evaluation methodology | Hardware, network, models, metrics, procedure | Now (fill in hardware after Phase A) |
| 7 | Results and discussion | F5–F10 interpreted: speedup or none, Karp–Flatt, ring vs PS vs async, straggler, restart | After Phase B |
| 8 | Challenges and limitations | Real bugs found and fixed (Appendix C); limitations (coordinator SPOF, trusted LAN, CPU, dropped features) | Now |
| 9 | Conclusion and future work | Objectives vs evidence; future: full S1, fp16, top-k, dashboard, TLS | After Phase B |
| App. A–D | User guide, protocol spec, test results (284 tests), team contributions | | Now |

**Figures:**

| ID | Figure | Source |
|---|---|---|
| F1 | Architecture (two planes) | Diagram |
| F2 | Ring all-reduce steps (N = 3) | Diagram |
| F3 | Per-node traffic: PS vs ring | Diagram |
| F4 | Auto-restart sequence (failure → checkpoint → restart with N−1) | Diagram |
| F5 | Speedup vs N, with the ideal line (B1, B2) | Benchmarks |
| F6 | Efficiency vs N | Benchmarks |
| F7 | Compute vs comm per step | Benchmarks |
| F8 | Comm time: PS vs ring (vs async) | Benchmarks |
| F9 | Loss curve with the restart event marked | Benchmarks |
| F10 | Straggler step time with vs without load balancing | Benchmarks |

**Writing rules:**
- Use numbers, not adjectives.
- Report negative results with their cause.
- Write Chapter 8 from the real bug list (Appendix C).

**Reading list:**
- Dean 2012 (DistBelief)
- Li 2014 (Parameter Server)
- Patarasuk & Yuan 2009 (bandwidth-optimal all-reduce)
- Sergeev 2018 (Horovod)
- Li 2020 (PyTorch Distributed)
- Moritz 2018 (Ray)
- Recht 2011 (Hogwild!)
- Ho 2013 (SSP)
- Goyal 2017 (large minibatch)
- Lin 2018 (Deep Gradient Compression)
- Amdahl 1967
- Karp & Flatt 1990

Check every citation before the final draft.

## 16. Presentation plan

**Format:** PowerPoint, 36 slides. The 16 core slides (problem, architecture, results, demo, conclusion) take about 12 minutes plus a ~5-minute demo. The 20 process slides (each with what it does, why we chose it, and how it works) are for a longer slot or the viva. Hide some of them if the time limit is short.

| # | Slide | Content | Owner |
|---|---|---|---|
| 1 | Title | TrainMesh, team, course | Comms |
| 2 | Problem | Idle machines; setup burden | Comms |
| 3 | Solution | Training script + `trainmesh join` | Comms |
| 4 | Objectives and scope | Goals, non-goals, final scope (§3) | Comms |
| 5 | Architecture | F1; two planes | Comms |
| 6 | PDC concepts map | Concept → module | Algorithms |
| 7 | Data parallelism done right | Fixed G, `b_i/G`, equivalence test | Training |
| 8 | PS vs ring vs async | F2, F3, traffic formulas, staleness | Algorithms |
| 9 | Fault tolerance | Heartbeats, auto-restart, F4 | Comms |
| 10 | Load balancing | Profiling, `b_i ∝ speed`, F10 | Training |
| 11 | **Live demo** | Script below | Training |
| 12 | Results: scalability | F5–F7, Karp–Flatt | Evaluation |
| 13 | Results: strategies and robustness | F8, F9 | Evaluation |
| 14 | Challenges and lessons | Ring deadlock avoidance, mutual auth, event-loop stalls, the Windows spawn guard | Algorithms |
| 15 | Limitations and future work | Coordinator SPOF, trusted LAN, CPU; full S1, fp16, dashboard | Evaluation |
| 16 | Conclusion | Objectives met with evidence; Q&A | Evaluation |

**Demo script (about 5 minutes):**
1. **Sim mode.** Run `python examples/mnist_sim.py`; loss falls in the console logs. This needs no network.
2. **Real cluster.** The laptop runs the coordinator; 2–3 PCs run `trainmesh join <ip>:29500 --token T --persist`.
3. **Fault.** Run with `max_restarts=1`, then close one worker's terminal mid-run. Training restarts from the last checkpoint with the remaining workers and finishes.
4. **Outcome.** Show the final accuracy next to the 1-worker baseline.

**Demo safety:**
- Keep a backup video recorded after Phase A.
- The day before, pre-download the datasets, apply the firewall rule and note the IP.
- 30 minutes before, do a dry run.

**Likely viva questions:**

| Question | Short answer |
|---|---|
| Why not PyTorch DDP? | DDP still needs ranks and env setup; the point is to implement PS and ring ourselves and hide the setup |
| How do you know the distributed result is correct? | Fixed G plus `b_i/G` scaling; the tests show N workers equal 1 worker to 1e-5 |
| Why is ring better than PS? | Per-node traffic stays about 2L, while the PS's grows as N·L |
| Sync vs async? | Sync gives consistent gradients but waits for the slowest worker; async doesn't wait, and staleness is bounded by `max_staleness` |
| What if a worker dies? | Heartbeats detect it, and the job restarts from the last checkpoint with the remaining workers (`max_restarts`) |
| What if the coordinator dies? | Single point of failure by design; resume from the checkpoint |
| Is unpickling code safe? | Only after mutual HMAC auth, and on a trusted LAN only; no TLS |
| How is ring deadlock avoided? | Send and receive run concurrently, and every receive has a timeout |
| What does Karp–Flatt show? | If the serial fraction grows with N, communication overhead is growing |

## 17. Running on a real cluster (checklist)

1. Install the same Python minor version, torch version and TrainMesh on every machine (`pip install dist/trainmesh-0.1.0-py3-none-any.whl`). Check with `trainmesh version`.
2. Put all machines on the same wired LAN, and note the coordinator's LAN IP (`ipconfig`). Never use 127.0.0.1 for a multi-machine job.
3. Open the ports on every machine; this needs admin:
   ```powershell
   New-NetFirewallRule -DisplayName "TrainMesh" -Direction Inbound -Protocol TCP -LocalPort 29500-29501 -Action Allow -Profile Private,Domain
   ```
4. On the main machine, run the training script. It waits for `min_workers`.
5. On each worker, run `trainmesh join <coordinator-ip>:29500 --token <token> --persist`.

## 18. Definition of done

- [x] Library installs from the built wheel; `trainmesh join` and `trainmesh version` work
- [x] Gradient-equivalence and N-vs-1 equivalence tests pass
- [x] Full test suite passes (273/273 on 6 Dec; Task 20 tests 17/17)
- [x] README covers install, quickstart, cluster setup, API, security, limitations and the fault-tolerance demo
- [x] Kill-worker auto-restart works (sim mode, verified by test)
- [ ] `examples/mnist_sim.py` run end to end with MNIST (examples are written; run them during Phase A/B)
- [ ] A real cluster of at least 2 machines completes a training run (Phase A)
- [ ] Benchmark results and figures F5–F10 generated from metrics logs (Phase B)
- [ ] Final report complete with references checked (Phase C)
- [ ] Slide deck final and rehearsed with the live demo; backup video recorded (Phase D)
- [ ] Each member can explain their modules (Phase E)
- [x] Published on PyPI: `pip install trainmesh` (https://pypi.org/project/trainmesh/)

## 19. Open questions

1. Exact submission date, and whether a PyPI release is required.
2. Lab machines: how many, wired Ethernet or not, admin rights for the firewall rule, and whether installing Python packages is allowed.
3. Owners for the Algorithms, Training and Evaluation areas (§11).
4. Is the PyPI name `trainmesh` available? Check before any upload.
5. Is a GPU available? The plan assumes CPU only.
6. Report: required template, page limit, citation style, submission format.
7. Presentation: date, time limit, whether a live demo is allowed in the lab, and whether every member must speak.

---

## Appendix A: Fix in the proposal before submitting

- Cover page: "Course: Data Visualization" should be **Parallel and Distributed Computing**.
- Title line: "Parallel Distribution & Computing" should be **Parallel and Distributed Computing**.
- Check "Department: Software Engineering" against the program "BS Data Science".

## Appendix B: Deviations from the proposal

| Proposal says | Built version does | Reason |
|---|---|---|
| Coordinator "sends shards" | Sends index plans; workers load data locally | Streaming samples saturates the network (D4) |
| User passes an optimizer | User passes an optimizer factory | Each replica's optimizer binds its own parameters |
| Faster machines get "larger shards" | Same step count; faster machines get a larger per-step batch | Uneven shards deadlock sync all-reduce (D5, D14) |
| Gradient "average" | `b_i/G`-weighted sum | A plain average is biased with uneven batches (D6) |
| Networking: sockets or gRPC | Custom asyncio TCP | D1 |
| Shared token | Mutual HMAC auth with domain separation | A fake coordinator would mean code execution on the workers (D11) |
| Fault tolerance: re-shard and continue | Auto-restart from checkpoint with fewer workers (S1-lite) | Simpler and tested; in-place recovery is future work (D13) |
| Gradient compression (fp16, top-k) | Not implemented | Dropped in the scope decision (§3) |
| Live dashboard | Console logs + `metrics.jsonl` | Dropped (S3) |
| 10-week plan | Code in about 2 days with an AI-assisted pipeline; evaluation and writing through December | Must finish before lab exams and finals |

## Appendix C: Build log and lessons (material for Chapter 8 and the viva)

The full record is in `.superpowers/sdd/2026-12-05-trainmesh-must-tier/progress.md`: every task, review, fix round and ruling. The folder is git-ignored, so copy what you need into `report/lessons-log.md`.

Real defects found by review or testing, and fixed:

| Problem | Cause | Fix |
|---|---|---|
| Corrupted frames for some payloads | `len(memoryview)` counts elements, not bytes | Count bytes via `memoryview.cast("B")` (D2) |
| Handshake crashed on malformed input | A lone Unicode surrogate in the MAC raised UnicodeEncodeError | Reject non-ASCII MACs; type-check every field |
| Worker trusted any coordinator | One-way authentication | Mutual HMAC auth with domain separation (D11) |
| `AsyncRunner.stop()` left callers hung forever | Loop stopped before cancelled tasks finished | Await the cancelled tasks before stopping the loop |
| Extra workers could abort a job they weren't in | Surplus registrations stayed monitored | `close_registration(keep=...)` releases surplus workers |
| Healthy workers declared dead | `torch._dynamo` lazy import blocked the event loop for 2–4 s | All heavy work moved to the executor (D19) |
| Unguarded sim script hung forever | The planned `parent_process()` guard check never fires during Windows spawn | Check `_inheriting` too, plus a worker watcher (D20) |
| PS mode could deadlock at epoch end | Epoch-end checkpoints were promised but not scheduled | One shared `checkpoint_due` rule on both sides (D16) |
| Async run aborted at the end | A fast worker waited for DONE with only `step_timeout` | Async DONE wait uses `job_timeout` (D15) |
| Straggler tests flaky | Delay = factor × noisy single-step compute | Median-based `StragglerDelay` (D17) |
| Mixed loopback/LAN ring failed obscurely | A loopback address was advertised to remote peers | Rejected with a clear error (D18) |
