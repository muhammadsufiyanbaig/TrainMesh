# TrainMesh

TrainMesh trains a standard PyTorch model across several ordinary computers on a local network using synchronous data parallelism (an asynchronous parameter-server mode is also available: `mode="async"` with `strategy="ps"`). The two synchronization strategies, ring all-reduce and a parameter server, are implemented from scratch over asyncio TCP rather than taken from `torch.distributed`.

One machine runs your training script (the coordinator). Every other machine runs a single command, `trainmesh join <ip>:29500 --token <token>`. For development you can run everything on one machine with simulated workers.

## Install

Python 3.10 or newer is required.

```powershell
# from PyPI (https://pypi.org/project/trainmesh/)
pip install trainmesh

# or from a source checkout (includes examples and benchmarks)
pip install -e ".[bench]"
```

- The `bench` extra adds `torchvision` and `matplotlib`, which the examples and benchmarks need.
- The `dev` extra adds `pytest`, `build` and `twine`.
- On machines without a GPU, install the smaller CPU build of torch first:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Check the install with `trainmesh version`.

## Quickstart (one machine)

`examples/mnist_sim.py` trains an MNIST MLP on 4 worker processes spawned on your own machine. No network setup is needed.

```powershell
python examples/mnist_sim.py --workers 4 --strategy ring --epochs 1
python examples/mnist_sim.py --workers 4 --strategy ps --epochs 1
```

Minimal script:

```python
import torch
from torch import nn
from trainmesh import Trainer

def make_dataset():                      # runs on every worker
    from torchvision import datasets, transforms
    return datasets.MNIST("./data", train=True, download=True,
                          transform=transforms.ToTensor())

model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))

trainer = Trainer(
    model,                               # your nn.Module
    make_dataset,                        # Dataset object, or zero-arg callable
    nn.CrossEntropyLoss(),               # must use mean reduction
    lambda params: torch.optim.SGD(params, lr=0.05, momentum=0.9),  # factory
    strategy="ring", epochs=3, global_batch_size=256,
)

if __name__ == "__main__":               # required on Windows (spawn)
    make_dataset()                       # download once here: concurrent downloads from spawned workers are unsafe
    trained = trainer.fit(local_workers=4)
```

Sim mode proves correctness and shows the communication pattern. It does not measure real speedup, because all workers share one CPU.

## Real cluster

1. Install the same Python minor version and the same torch version on every machine, then install TrainMesh.
2. Connect all machines to the same wired LAN or subnet. Wi-Fi works but adds noise to timings. Note the coordinator's IP address (`ipconfig`).
3. On every machine, open the ports (needs an administrator PowerShell):

   ```powershell
   New-NetFirewallRule -DisplayName "TrainMesh" -Direction Inbound -Protocol TCP -LocalPort 29500-29501 -Action Allow -Profile Private,Domain
   ```

   The cluster examples and benchmarks need the `[bench]` extra (torchvision, matplotlib), so install it with `pip install -e ".[bench]"`. Port 29500 is the control port (coordinator) and 29501 is the data port (worker-to-worker ring traffic).
4. On the main machine, run the coordinator script. It prints its address and waits for `min_workers` workers:

   ```powershell
   python examples/mnist_cluster.py --token lab-secret --workers 3 --strategy ring
   ```

5. On each worker machine:

   ```powershell
   trainmesh join <coordinator-ip>:29500 --token lab-secret
   ```

   Workers on the coordinator's own machine must also join with its LAN IP, not `127.0.0.1`. Otherwise the other machines would be told to dial their own loopback, so the coordinator rejects a plan that mixes loopback and LAN workers.

`trainmesh join` options:

| Option | Default | Meaning |
|---|---|---|
| `address` | required | Coordinator `HOST[:PORT]`; the port defaults to 29500 |
| `--token` | env `TRAINMESH_TOKEN` | Shared secret. Prefer the environment variable to keep it out of shell history |
| `--data-port` | 29501 | Port this worker listens on for ring peers |
| `--data-host` | `0.0.0.0` | Interface the data server binds to |
| `--device` | `cpu` | Torch device |
| `--connect-timeout` | 30 | Seconds to keep retrying the coordinator (retry every 1 s) before exiting with code 1 |
| `--persist` | off | Rejoin after each job finishes. Useful for repeated benchmark runs |
| `--slowdown` | 0 | **Testing only.** Slow this worker by factor `F >= 0` to demonstrate a straggler: each step sleeps `F` times the median of its recent compute times (the first step is not delayed) |

Workers may be started before the coordinator; they retry until `--connect-timeout`. A worker with a wrong token or mismatched Python, torch or TrainMesh version receives an error message and exits with code 1, and the coordinator keeps waiting for valid workers.

## API

```python
Trainer(model, dataset, loss_fn, optimizer, *, mode="sync", strategy="ring",
        epochs=1, global_batch_size=256, compression=None, checkpoint_every=50,
        seed=0, max_steps=None, device="cpu", run_dir="runs",
        heartbeat_interval=1.0, dead_after=5.0, step_timeout=60.0,
        ready_timeout=600.0, load_balance=True, profile_steps=10,
        max_staleness=4)

Trainer.fit(*, host="0.0.0.0", port=29500, token=None, min_workers=1,
            local_workers=None, resume=None, join_timeout=None,
            local_slowdowns=None, max_restarts=0) -> nn.Module
```

`Trainer` arguments:

| Argument | Meaning |
|---|---|
| `model` | The `nn.Module` to train. Its initial weights are broadcast to all replicas before step 0 |
| `dataset` | A `Dataset` object, or a zero-argument callable that builds one. Prefer a callable: each worker then builds the data locally and only indices travel over the network. All workers must report the same dataset length, otherwise the job stops before step 0 |
| `loss_fn` | Loss module or callable. It must use **mean reduction**, because the `b_i/G` scaling assumes a per-batch mean |
| `optimizer` | A **factory**, e.g. `lambda params: torch.optim.SGD(params, lr=0.05)`. Each replica's optimizer must be bound to that replica's own parameters |
| `mode` | `"sync"` (default) or `"async"`. `"async"` requires `strategy="ps"`; with `"ring"` it raises `ValueError`. See [Asynchronous mode](#asynchronous-mode) |
| `max_staleness` | Async mode only: a pushed gradient is dropped when the server's parameter version is more than this many versions ahead of the version the worker computed it on (int >= 0, default 4) |
| `strategy` | `"ring"` (ring all-reduce) or `"ps"` (parameter server) |
| `epochs` | Number of epochs |
| `global_batch_size` | Fixed global batch `G`, split across workers. It must be at least the number of workers and no larger than the dataset |
| `compression` | `None`. `"fp16"` raises `NotImplementedError` with either strategy (roadmap S4). `"topk"` requires `strategy="ps"`: with `"ring"` it raises `ValueError`, and with `"ps"` it raises `NotImplementedError` (roadmap C1) |
| `checkpoint_every` | Checkpoint every N steps and at each epoch end |
| `seed` | Seed for the shuffling permutation |
| `max_steps` | Stop after this many steps (used by benchmarks) |
| `device` | Reserved. In this release workers choose their device with `trainmesh join --device cuda`, sim mode runs on CPU, and the returned model is on CPU |
| `run_dir` | Base directory for runs |
| `heartbeat_interval`, `dead_after` | Heartbeat period and the silence (seconds) after which a worker is declared dead |
| `step_timeout` | Seconds a step may take before it is treated as a failure |
| `ready_timeout` | Seconds to wait for workers to build their dataset and report ready |
| `load_balance` | `True` (default): each worker measures its speed at startup and the coordinator splits `G` in proportion to it. `False`: equal split. The result is mathematically identical either way; only the speed differs |
| `profile_steps` | Number of forward/backward steps each worker times for the speed profile (>= 1, default 10) |

`fit()` arguments:

| Argument | Meaning |
|---|---|
| `host`, `port` | Coordinator bind address for cluster mode |
| `token` | Shared secret workers must present. **Required in cluster mode**: `fit()` raises `ValueError` if `local_workers` is not set and `token` is empty. In sim mode it is generated automatically if omitted |
| `min_workers` | Training starts once this many workers have joined |
| `local_workers` | If set, run in sim mode: spawn this many local worker processes. Sim mode forces host `127.0.0.1`, an OS-assigned port and `min_workers = local_workers`. The script needs an `if __name__ == "__main__":` guard (mandatory on Windows, where children are spawned); without it you get a `RuntimeError` |
| `resume` | Path to an earlier run directory, e.g. `"runs/20261210-141500-ring"`. Training continues from its latest checkpoint |
| `join_timeout` | Seconds to wait for `min_workers`; `None` waits indefinitely |
| `local_slowdowns` | Sim mode only, **for testing**: one factor per local worker (length must equal `local_workers`). A worker with factor `F` is delayed each step by `F` times the median of its recent compute times (the first step is not delayed), simulating a slow machine. Default `None` (no slowdown) |
| `max_restarts` | Int >= 0, default 0. When a worker fails (`TrainingAborted`, including `WorkerLost` in sim mode), `fit()` resumes from the latest checkpoint in the same run directory with one fewer worker, up to this many times, then re-raises. Sim mode lowers `local_workers` by 1 and spawns fresh workers; cluster mode lowers `min_workers` by 1 and sets `join_timeout` to 60 s if unset, so survivors must rejoin (`trainmesh join --persist`). Other errors (bad plan, dataset errors, the `__main__` guard) are never retried. Each restart is logged as a `restart` event in `metrics.jsonl` |

It returns the trained model with the final weights loaded.

Classes defined in your `__main__` script are pickled by value. Classes in your own importable modules must be registered with `cloudpickle.register_pickle_by_value(module)`, otherwise workers cannot import them.

### Run directory

Each run writes to `runs/<YYYYmmdd-HHMMSS>-<strategy>/`:

- `metrics.jsonl`: one JSON event per line (steps, loss, per-worker compute and communication time, run events).
- `checkpoints/`: model weights, buffers and optimizer state. Checkpoints are written atomically and the last 2 are kept.

## How it works

**Two planes.**
- The control plane is one TCP connection per worker to the coordinator (port 29500). It carries the handshake, job spec, plans, heartbeats, metrics and checkpoints, and in parameter-server mode also gradients and parameters.
- The data plane (ring mode) is a direct TCP connection from each worker to its right-hand neighbour (port 29501). Gradients never pass through the coordinator, so it is not a bottleneck.
- Messages use a hand-written binary frame (`magic, version, type, header length, payload length, JSON header, raw payload`). Gradients and parameters travel as raw fp32 bytes with no pickle. Network waits are bounded by timeouts or heartbeat liveness checks, so a silent hang becomes an explicit error.

**Fixed global batch and exact gradients.**
- Every epoch has a permutation of the dataset, seeded with `seed + epoch` and computed identically on every worker. Step `t` covers `P[t*G : (t+1)*G]`, and worker `i` takes its own disjoint sub-slice of `b_i` samples, with `sum(b_i) = G`.
- Each worker computes the mean loss over its `b_i` samples, runs backward, and scales its gradient by `b_i / G`. The scaled gradients are summed across workers.
- The sum equals the mean gradient over all `G` samples, so synchronous training matches single-machine SGD on the same global batch. This is verified by a test comparing 1 and 4 workers. Because `G` is the same for any worker count, no learning-rate rescaling is needed when you add machines.

**Ring all-reduce vs parameter server.**
- Ring: the flat gradient is split into `N` chunks. A reduce-scatter phase (`N-1` steps) leaves each worker with one fully summed chunk, then an all-gather phase (`N-1` steps) circulates the summed chunks. Send and receive run concurrently to avoid socket-buffer deadlock. Each worker sends and receives `2(N-1)/N * L` bytes per step (`L` is the gradient size), which stays roughly constant as `N` grows. Every replica applies the identical update locally.
- Parameter server: every worker pushes its scaled gradient to the coordinator, which sums them, runs the optimizer and sends the new parameters back. The server handles `N * L` bytes in each direction per step, which grows linearly with `N`. The benchmarks are designed to show this difference.

**Load balancing.** At startup each worker times a few forward/backward passes on its own machine (`profile_steps`, default 10) and reports samples/s in its READY message. The coordinator splits the global batch `G` in proportion to those speeds, so a fast machine gets a larger `b_i` and a slow one a smaller `b_i`, and they finish each step at about the same time. Because gradients are still scaled by `b_i / G` and summed, the update is identical to an equal split. If any worker has no valid speed (profiling failed or `load_balance=False`) the split falls back to equal. The chosen `batch_sizes` are written to the `run_start` event, and a `load_balance` event is logged per worker.

**Checkpoints.** Rank 0 sends its model and optimizer state every `checkpoint_every` steps and at each epoch end. The coordinator writes it atomically and keeps the last 2. `fit(resume="runs/<run_dir>")` restores the latest one. Model state is loaded with `torch.load(..., weights_only=True)`.

The full design, wire protocol and rationale are in [masterplan.md](masterplan.md).

## Security

TrainMesh is built for a trusted local network. Read this before using it anywhere else.

- **Authentication.** Workers prove they know the shared token with an HMAC-SHA256 challenge-response (the coordinator sends a random nonce and the worker returns `HMAC(token, nonce)`, compared in constant time). The token itself is never sent over the wire and is never logged.
- **Mutual authentication.** The worker also verifies that the coordinator knows the token. This matters because workers unpickle the job that the coordinator sends: a worker must not accept a job from something that merely answers on the right port.
- **The job spec is code execution.** The model, loss, optimizer factory and dataset are shipped with `cloudpickle`, and unpickling runs code on the worker. The job is accepted only after authentication, but anyone holding the token can run arbitrary code on every worker. Share the token only with machines you control.
- **No TLS.** Traffic is not encrypted or integrity-protected. An active man-in-the-middle on the network could relay the handshake and then inject frames, including a malicious job spec. The token protects against stray or unauthorized clients, not against an attacker who controls the network path.
- **Never expose ports 29500 and 29501 to the internet.** Do not forward them on a router and do not open them on public network profiles. The firewall rule above is limited to the Private and Domain profiles.

Model and optimizer state, gradients and parameters never use pickle on the hot path.

## Benchmarks

Benchmarks run the same model and global batch for each strategy and worker count (default: 20 warm-up steps, then timed steps, 3 repeats) and write a results JSON after every run, so partial results survive a crash.

Sim-mode smoke run (no dataset download, no network setup):

```powershell
python -m benchmarks.run_benchmark --local --model synthetic --workers 1 2 --strategies ring ps --repeats 1 --steps 60
```

Full benchmark in sim mode, then plots:

```powershell
python -m benchmarks.run_benchmark --local --model mlp --workers 1 2 3 4
python -m benchmarks.plot_results benchmarks/results/results.json --out report/figures
```

On a real cluster, start the benchmark on the coordinator and run `trainmesh join <ip>:29500 --token <token> --persist` on each worker so they rejoin for every run:

```powershell
python -m benchmarks.run_benchmark --host 0.0.0.0 --token lab-secret --model mlp --workers 1 2 3 4 --eval
```

Options: `--model {synthetic,mlp,cnn}`, `--workers`, `--strategies`, `--steps`, `--warmup`, `--repeats`, `--global-batch`, `--out`, `--port`, `--eval`, `--straggler FACTOR` (sim mode: slow worker 0 by FACTOR), `--no-load-balance` (equal split). Each result row records `load_balance` and `straggler`. The `mlp` and `cnn` models download MNIST and CIFAR-10 through torchvision.

Training flags: `--epochs INT` (default 1, `--steps` still caps the run), `--lr FLOAT` (0.05) and `--momentum FLOAT` (0.0); all three are recorded in `meta`. The default is one epoch of plain SGD, which cannot show that the model learns, so for an accuracy run use several epochs:

```powershell
python -m benchmarks.run_benchmark --model cnn --local --workers 4 --strategies ring --threads-per-worker 2 --net-mbps 1000 --epochs 5 --steps 975 --warmup 10 --repeats 1 --lr 0.05 --momentum 0.9 --eval --out benchmarks/results/cnn-acc.json
```

Straggler chart (run twice, once with `--straggler FACTOR` and once more with `--no-load-balance`, then compare):

```powershell
python -m benchmarks.plot_results --straggler benchmarks/results/straggler-lb.json benchmarks/results/straggler-nolb.json --out report/figures/straggler
```

Fault-tolerance demo (kills one worker around step 5, resumes from the step-4 checkpoint with fewer workers), then the loss curve with the restart marked:

```powershell
python -m benchmarks.fault_demo --model mlp --workers 3
python -m benchmarks.plot_results --loss-restart runs/fault-demo/<run>/metrics.jsonl --out report/figures/fault
```

Run benchmarks from the repository root. Sim-mode numbers show correctness and communication patterns, not real speedup: use a wired cluster for scaling results.

### Emulated cluster (one machine)

Two things make plain sim-mode numbers misleading on one machine, and both have a fix:

- **Unfair thread split.** By default each worker gets `cores // N` threads, so the 1-worker baseline gets all the cores and looks faster per step than it should. `fit(local_threads=K)` (benchmark flag `--threads-per-worker K`) gives every worker the same `K` threads regardless of `N`. On an 8-core machine, `2` is a good choice.
- **Free communication.** Loopback is nearly instant, so the parameter-server bottleneck stays hidden. Setting `TRAINMESH_NET_MBPS` (egress bandwidth in Mbit/s, > 0) and `TRAINMESH_NET_LATENCY_MS` (one-way latency per frame, >= 0) makes every process behave like a node with one NIC. Spawned workers inherit these variables. A parameter server sends `N * L` bytes per step through one NIC, so it is serialized, while each ring node sends about `2 * L`.

```powershell
python -m benchmarks.run_benchmark --local --model synthetic --workers 1 2 4 --strategies ring ps --threads-per-worker 2 --net-mbps 1000 --net-latency-ms 0.2
python -m benchmarks.run_benchmark --local --model synthetic --workers 1 2 4 --strategies ring ps --threads-per-worker 2 --net-mbps 100
```

The variables are read on every send, so they also work with your own scripts (set them before `fit`). Each result row and the `meta` record store `threads_per_worker`, `net_mbps` and `net_latency_ms`.

- The model is egress only: each process is one node, and all its connections (control plane and ring) share one emulated NIC. Ingress is not modelled.
- Results are an emulation; real-LAN numbers may differ.
- Sub-millisecond latency cannot be represented reliably on Windows (the timer tick is raised to about 1 ms), so a latency below 1 ms is effectively about 1 ms.
- Low bandwidth has two limits. Let `frame_time = model parameter bytes * 8 / (net_mbps * 1e6)` seconds.
  - The coordinator's broadcast timeout is a fixed 5 s per send (`_BROADCAST_TIMEOUT` in `coordinator/registry.py`) and includes the wait for the node's egress lock. JOB_SPEC, the initial PARAMS and sync-PS broadcasts are serialized, so the last worker's send finishes after about `N * frame_time`. Keep `N * frame_time` well under 5 s. For example, a model of about 1 MB needs roughly 10 Mbit/s or more at N=4; the benchmarks' 100 to 1000 Mbit/s is safe.
  - For the parameter server, keep `step_timeout > (N + 1) * frame_time`, and keep `dead_after` above the largest frame's transmit time, or healthy workers will look dead.

## Running tests

```powershell
# unit tests (fast)
python -m pytest -q -m "not integration"

# integration tests (spawn processes, bind 127.0.0.1)
python -m pytest -q -m integration
```

Install the test dependencies with `pip install -e ".[dev]"`. Tests bind only to `127.0.0.1` and never download datasets.

## Fault tolerance demo

`fit(max_restarts=K)` turns a worker failure into a resume instead of an exception. The fixed global batch `G` makes a resume with fewer workers mathematically equivalent (a cross-worker-count resume matched to about 3e-8).

Sim mode:

```python
trainer.fit(local_workers=3, max_restarts=2)
```

- While it trains, kill one worker process (Task Manager, or `taskkill /PID <pid> /F`).
- The coordinator aborts the step, reloads the latest checkpoint from the same run directory and restarts with 2 fresh workers.
- A `restart` event `{restart, from_step, workers, reason}` is appended to `metrics.jsonl`, and a WARNING is logged.

Cluster mode:

```python
trainer.fit(token="lab-secret", min_workers=3, max_restarts=2, join_timeout=60)
```

- Start every worker with `trainmesh join <ip>:29500 --token lab-secret --persist`.
- After a failure the survivors rejoin automatically and the run continues from the last checkpoint once `min_workers - 1` of them are back.
- A restart loses the steps since the last checkpoint, so lower `checkpoint_every` to lose less.
- Auto-restart only applies to failures after training has started (at least one `step` event written in that attempt). Startup failures such as join timeouts or dataset errors are raised immediately.
- After a restart, `metrics.jsonl` contains a second `run_start`, and the steps after the last checkpoint appear twice.

## Asynchronous mode

`Trainer(..., strategy="ps", mode="async", max_staleness=4)` removes the barrier between workers:

- Each worker computes the **local mean** gradient of its slice (no `b_i/G` scaling) and pushes it without waiting for the others.
- The coordinator applies every push immediately as **one optimizer step** (serialized by a lock) and replies with the fresh parameters to that worker only.
- The server keeps a parameter `version`, incremented on every applied push. A worker sends the version its gradient was computed on; `staleness = server_version - worker_version`. If `staleness > max_staleness`, the gradient is dropped (not applied) and the reply still carries the current parameters.
- Because each push is its own optimizer step, a run with `N` workers takes up to `N` times more optimizer steps than sync mode, so learning-rate semantics differ from sync mode (the result is not equal to a sync run, and not reproducible run to run). Tune the learning rate for async.
- Each `step` event in `metrics.jsonl` carries the worker's last `staleness` and `applied` flag; `run_end` records `pushes_applied` and `pushes_dropped`.
- In async mode `step_summary` loss mixes parameter versions, so read it as a trend, not an exact per-step loss.
- After its last step a worker waits for DONE up to the job timeout rather than `step_timeout`, so a fast worker is not killed while a slow one finishes.
- Checkpoints taken before the final step are approximate (other workers keep pushing while rank 0 reports its state). Resuming starts all workers from the checkpointed step.

## Limitations and roadmap

This release implements the Must tier of the plan. These features are not implemented yet; each maps to an ID in [masterplan.md](masterplan.md) §3.

| ID | Feature | Status in this release |
|---|---|---|
| S1 | Automatic fault recovery | S1-lite done: `fit(max_restarts=K)` restarts from the latest checkpoint with one fewer worker (see [Fault tolerance demo](#fault-tolerance-demo)). Full in-place recovery (continuing without a restart) is future work |
| S2 | Load balancing from a speed profile | Done. Workers profile themselves at startup and `G` is split in proportion to speed (`load_balance=True`). `--slowdown` / `local_slowdowns` simulate stragglers for testing |
| S3 | Live terminal dashboard | Future work. Read `metrics.jsonl` instead |
| S4 | fp16 gradient compression | Future work. `compression="fp16"` raises `NotImplementedError` with either strategy |
| S5 | Asynchronous parameter server | Done. `Trainer(strategy="ps", mode="async", max_staleness=4)`; benchmarks accept `--strategies ps-async`. With `strategy="ring"` it raises `ValueError` |
| S6 | Network emulation in sim mode | S6-lite done (egress bandwidth + latency via env vars) |
| C1 | Top-k compression | Future work. `compression="topk"` raises `NotImplementedError` with `strategy="ps"`; with `strategy="ring"` it raises `ValueError` first |
| C2, C3 | Could-tier features from [masterplan.md](masterplan.md) §3 | Future work |

Other limits:

- The coordinator is a single point of failure. If it dies, the run ends; on-disk checkpoints and manual resume are the only mitigation.
- CPU first: workers use CUDA only when started with `trainmesh join --device cuda`; `Trainer(device=...)` is reserved; sim mode runs on CPU. Tensors are moved to CPU before being sent.
- Trusted LAN only (see Security). No TLS, and the job spec is unpickled code.
- Every machine must run the same Python minor version, torch version and TrainMesh version; mismatches are rejected at the handshake.
- Model parallelism and frameworks other than PyTorch are out of scope.

## License

MIT. See [LICENSE](LICENSE).
