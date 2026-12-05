# TrainMesh Must-Tier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Must tier (M1–M10) of TrainMesh: a pip-installable library that trains a PyTorch model with synchronous data parallelism (ring all-reduce or parameter server) across machines joined by `trainmesh join`, plus a local simulation mode, checkpoints, metrics, benchmarks and packaging.

**Architecture:** One coordinator (asyncio, in the user's process) and N workers. The control plane is one TCP connection per worker to the coordinator, carrying length-prefixed frames with a JSON header and a raw payload. In ring mode there is also a data plane: worker-to-worker TCP links forming a ring. A worker runs its training loop on the main thread and all network I/O on a background asyncio thread. Data never travels; each step every worker takes a disjoint slice of a seeded global permutation, scales its gradient by `b_i / G`, and the gradients are summed.

**Tech Stack:** Python ≥3.10 (dev venv: 3.13), torch (CPU), numpy, cloudpickle; pytest; matplotlib + torchvision for examples and benchmarks.

**Spec:** `masterplan.md` (repo root). §4 architecture, §5 decisions D1–D12, §6 API, §7 protocol, §8 algorithms, §9 layout, §12 tests, §13 benchmarks. When this plan and the spec conflict, the spec wins unless this plan records a deviation (see "Deviations from spec").

## Global Constraints

- **Interpreter:** `PY = C:\Users\I-TECH\.venvs\trainmesh\Scripts\python.exe` (venv outside OneDrive). Never create a venv inside the repo.
- **NO TEST EXECUTION by agents (user rule).** Write tests, never run `pytest`. The only allowed checks are `& $PY -m compileall -q src tests benchmarks examples` and `& $PY -c "import <module>"`. Each task lists the exact pytest command for the user to run.
- **NO git commit / push / PR (user rule).** Do not run `git add` or `git commit`. The controller tracks diffs with file snapshots.
- Package `trainmesh`, src layout (`src/trainmesh/`), version `0.1.0`, `requires-python = ">=3.10"`, core deps exactly `torch>=2.1`, `numpy>=1.24`, `cloudpickle>=2.2`.
- **Ports:** control default `29500`, data default `29501`.
- **Frame format** (big-endian): `| magic b"TM" 2B | version 1B (=1) | type 1B | header_len 4B | payload_len 8B | header JSON UTF-8 | payload raw |`, i.e. `struct.Struct(">2sBBIQ")` = 16 bytes.
- **MsgType values:** HELLO=1, CHALLENGE=2, AUTH=3, WELCOME=4, JOB_SPEC=5, READY=6, PLAN=7, PARAMS=8, HEARTBEAT=9, METRICS=10, GRAD_PUSH=11, RING_CHUNK=12, COMM_FAILURE=13, (14 reserved), CKPT_STATE=15, ABORT=16, DONE=17, ERROR=18, PEER_HELLO=19.
- **No pickle on the hot path.** Gradients and params travel as raw fp32 bytes. `cloudpickle` is used only for JOB_SPEC, and only after authentication. Model/optimizer state travels as `torch.save` bytes and is loaded with `torch.load(..., weights_only=True)`.
- **Auth:** HMAC-SHA256 challenge-response, compared with `hmac.compare_digest`. The token is never sent and never logged.
- **Math:** fixed global batch `G`; per-step slice of a seeded permutation; each worker scales its gradient by `b_i / G`; gradients are summed. Same `G` for every worker count.
- **Every network receive has a timeout or is guarded by a liveness check** (heartbeat or EOF). No silent infinite hangs.
- **Defaults:** `heartbeat_interval=1.0`, `dead_after=5.0`, `step_timeout=60.0`, `ready_timeout=600.0`, `checkpoint_every=50`, keep last 2 checkpoints, `connect_timeout=30.0`, `job_timeout=3600.0`.
- **Tests bind only to `127.0.0.1`.** Never `0.0.0.0` in tests, because that triggers a Windows Firewall popup. Tests never download datasets (synthetic `TensorDataset` only).
- **Logging:** library code uses `logging.getLogger("trainmesh.<module>")`; no `print` except in `cli.py`, examples and benchmarks.
- **Async tests:** pytest-asyncio is not installed. Async tests are sync functions that call `asyncio.run(...)`.
- **Windows:** multiprocessing uses the `spawn` context. Every runnable script has an `if __name__ == "__main__":` guard.

## Review Focus

1. **Worker started before the coordinator, or wrong address.** The worker retries every 1 s until `connect_timeout`, then exits with code 1 and a message naming `host:port`. Test: Task 9 `test_unreachable_coordinator_exits_1`.
2. **Wrong token or mismatched versions.** That worker receives ERROR with the reason and exits 1. The coordinator keeps waiting, and the job proceeds once enough valid workers join. Tests: Task 10 `test_wrong_token_rejected_then_valid_worker_registers`, Task 3 `test_version_mismatch_rejected`.
3. **Workers report different dataset lengths** (different local data). The job stops before step 0 with a message naming both lengths, and all workers exit 1. Test: Task 11 `test_dataset_length_mismatch_aborts`.
4. **Dataset smaller than `G`, `G` < number of workers, or resuming a finished run.** A clear `ValueError` before step 0; workers get ERROR and exit 1. Tests: Task 7 `test_make_plan_errors`, Task 11 `test_global_batch_smaller_than_workers_fails`.
5. **Sim mode without a `__main__` guard** (a spawned child re-runs the script). A clear `RuntimeError` telling the user to add the guard. Test: Task 12 `test_fit_in_child_process_raises`.

## Deviations from spec (Must tier)

- **No CKPT_REQ.** Rank 0 pushes CKPT_STATE on the schedule `checkpoint_due(...)` that both sides compute (type 14 stays reserved).
- **`Comm` methods take an explicit `step` argument:** `allreduce_sum(step, flat)`, `ps_step(step, flat_grad)`. `send_checkpoint(...)` is added to the interface.
- **D7 buffer broadcast is deferred.** Checkpoint and final buffers (e.g. BatchNorm stats) come from rank 0's CKPT_STATE. In PS mode the coordinator copies rank 0's buffers into its model.
- **`fit(resume=...)` takes a run-directory path**, not `True`.
- **`rich` is not a dependency yet** (dashboard S3 is Should tier).
- **Should/Could features fail loudly.** `mode="async"` and `compression="fp16"|"topk"` raise `NotImplementedError` with the tier ID.
- **Data server bind address:** the worker binds its data server to `data_host` (default `0.0.0.0`; sim mode and tests use `127.0.0.1`).

## File Structure

```
pyproject.toml  .gitignore  README.md  LICENSE
src/trainmesh/
  __init__.py  __main__.py  _version.py  errors.py  config.py  cli.py
  protocol/  messages.py  framing.py  transport.py  auth.py
  training/  sampler.py  gradients.py  jobspec.py  trainer.py
  coordinator/  planner.py  param_server.py  checkpoint.py  registry.py  server.py
  worker/  runtime.py  comm.py  loop.py  ring.py  peers.py  control.py  agent.py
  monitor/  metrics.py
  sim/  local.py
tests/  __init__.py  fakes.py  helpers.py  test_*.py
examples/  mnist_sim.py  mnist_cluster.py  cifar_cluster.py
benchmarks/  __init__.py  models.py  analysis.py  run_benchmark.py  plot_results.py
```

Every package directory has an `__init__.py`.

**Verification command for every task (agent runs this, nothing else):**

```powershell
$PY = "C:\Users\I-TECH\.venvs\trainmesh\Scripts\python.exe"
& $PY -m compileall -q src tests
```

Expected: no output and exit code 0.

---

### Task 1: Scaffolding, errors, TrainConfig

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/trainmesh/__init__.py`, `src/trainmesh/_version.py`, `src/trainmesh/errors.py`, `src/trainmesh/config.py`
- Create (empty `__init__.py`): `src/trainmesh/{protocol,training,coordinator,worker,monitor,sim}/__init__.py`, `tests/__init__.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `trainmesh.__version__ == "0.1.0"`.
  - `errors.py` classes:
    - `TrainMeshError(Exception)`
    - `ProtocolError(TrainMeshError)`
    - `ConnectionClosed(TrainMeshError, ConnectionError)`
    - `HandshakeError(TrainMeshError)`
    - `Aborted(TrainMeshError)`
    - `TrainingAborted(TrainMeshError)` with `__init__(self, reason: str, last_checkpoint: Path | None = None)` and attributes `.reason`, `.last_checkpoint`.
  - `config.TrainConfig` dataclass with fields, in this order and with these defaults: `epochs=1, global_batch_size=256, mode="sync", strategy="ring", compression=None, checkpoint_every=50, seed=0, max_steps=None, device="cpu", heartbeat_interval=1.0, dead_after=5.0, step_timeout=60.0, ready_timeout=600.0`. Methods: `validate() -> None` and `to_dict() -> dict` (`dataclasses.asdict`).
  - `trainmesh/__init__.py` exports `__version__`, `TrainConfig`, `TrainingAborted`.

- [ ] **Step 1: pyproject + .gitignore + package skeleton**

`pyproject.toml`:
- Build backend: setuptools (`setuptools>=68`).
- `[project]`: `name="trainmesh"`; `dynamic=["version"]` with `[tool.setuptools.dynamic] version = {attr = "trainmesh._version.__version__"}`; `requires-python=">=3.10"`; dependencies as in Global Constraints.
- Optional extras: `bench = ["torchvision", "matplotlib"]`, `dev = ["pytest>=7", "build", "twine"]`.
- `[project.scripts] trainmesh = "trainmesh.cli:main"`.
- `[tool.setuptools.packages.find] where = ["src"]`.
- `[tool.pytest.ini_options]`:
  - `testpaths = ["tests"]`
  - `pythonpath = ["."]`
  - `markers = ["integration: end-to-end runs that spawn processes"]`
  - `faulthandler_timeout = 120`
  - `addopts = "-ra"`

`.gitignore`: `__pycache__/`, `*.pyc`, `*.egg-info/`, `build/`, `dist/`, `.pytest_cache/`, `runs/`, `data/`, `~$*`.

- [ ] **Step 2: Write `tests/test_config.py`**

```python
def test_defaults_are_valid(): TrainConfig().validate()
def test_version(): assert trainmesh.__version__ == "0.1.0"
@pytest.mark.parametrize("kwargs, exc, match", [
    (dict(epochs=0), ValueError, "epochs"),
    (dict(global_batch_size=0), ValueError, "global_batch_size"),
    (dict(strategy="tree"), ValueError, "strategy"),
    (dict(mode="turbo"), ValueError, "mode"),
    (dict(mode="async", strategy="ring"), ValueError, "async mode requires strategy='ps'"),
    (dict(mode="async", strategy="ps"), NotImplementedError, "S5"),
    (dict(compression="topk", strategy="ring"), ValueError, "topk compression requires strategy='ps'"),
    (dict(compression="topk", strategy="ps"), NotImplementedError, "C1"),
    (dict(compression="fp16"), NotImplementedError, "S4"),
    (dict(compression="zip"), ValueError, "compression"),
    (dict(checkpoint_every=0), ValueError, "checkpoint_every"),
    (dict(max_steps=0), ValueError, "max_steps"),
    (dict(step_timeout=0), ValueError, "step_timeout"),
    (dict(heartbeat_interval=1.0, dead_after=1.0), ValueError, "dead_after"),
])
def test_invalid(kwargs, exc, match):
    with pytest.raises(exc, match=match): TrainConfig(**kwargs).validate()
def test_to_dict(): assert TrainConfig(epochs=2).to_dict()["epochs"] == 2
```

- [ ] **Step 3: Implement `errors.py`, `config.py`, `_version.py`, `__init__.py`**

`validate()` check order:
1. Numeric fields are positive (`epochs`, `global_batch_size`, `checkpoint_every`, `max_steps` if set, every timeout).
2. `dead_after > heartbeat_interval`.
3. Strategy is in `{"ring", "ps"}`.
4. Mode: anything other than `"sync"`/`"async"` → ValueError. `"async"` + non-ps → ValueError. `"async"` + ps → `NotImplementedError("async mode is planned (Should tier S5) and not implemented yet")`.
5. Compression:
   - `None` → ok.
   - `"topk"` + ring → ValueError.
   - `"topk"` + ps → `NotImplementedError(... "C1" ...)`.
   - `"fp16"` → `NotImplementedError(... "S4" ...)`.
   - anything else → ValueError.

- [ ] **Step 4: Install editable + verify**

```powershell
& $PY -m pip install -e ".[dev,bench]"
& $PY -m compileall -q src tests
& $PY -c "import trainmesh; print(trainmesh.__version__)"
```

Expected: install succeeds, and the last command prints `0.1.0`.

- [ ] **Step 5: User test command:** `& $PY -m pytest -q tests/test_config.py`

---

### Task 2: Framing and transport

**Files:**
- Create: `src/trainmesh/protocol/messages.py`, `src/trainmesh/protocol/framing.py`, `src/trainmesh/protocol/transport.py`, `tests/fakes.py`
- Test: `tests/test_framing.py`, `tests/test_transport.py`

**Interfaces:**
- Consumes: `errors.ProtocolError`, `errors.ConnectionClosed`.
- Produces:
  - **`messages.py`:**
    - `MAGIC = b"TM"`, `PROTOCOL_VERSION = 1`
    - `class MsgType(IntEnum)` with the values in Global Constraints
    - `MAX_HEADER_BYTES = 1 << 20`, `MAX_PAYLOAD_BYTES = 4 << 30`
    - `DEFAULT_CONTROL_PORT = 29500`, `DEFAULT_DATA_PORT = 29501`
  - **`framing.py`:**
    - `PREFIX = struct.Struct(">2sBBIQ")`, `READ_CHUNK = 1 << 20`
    - `@dataclass(frozen=True) class Frame: type: MsgType; header: dict; payload: bytes = b""`
    - `encode_prefix(type: MsgType, header: dict, payload_len: int) -> bytes` (prefix + header JSON)
    - `encode_frame(frame: Frame) -> bytes`
    - `async read_frame(reader: asyncio.StreamReader, *, max_payload: int = MAX_PAYLOAD_BYTES, on_progress: Callable[[], None] | None = None) -> Frame`
  - **`transport.py`:**
    - `class Connection` with:
      - `__init__(reader, writer)`
      - property `peer_host: str`
      - property `closed: bool`
      - `async send(type: MsgType, header: dict | None = None, payload: bytes | bytearray | memoryview = b"") -> None`
      - `async recv(timeout: float | None = None, on_progress=None) -> Frame`
      - `async close() -> None`
    - `async open_connection(host: str, port: int, *, timeout: float = 10.0) -> Connection`
    - `async serve(handler: Callable[[Connection], Awaitable[None]], host: str, port: int) -> asyncio.Server`
  - **`tests/fakes.py`:** `async connection_pair() -> tuple[Connection, Connection, asyncio.Server]` (client, server-side, server), on `127.0.0.1:0`.

- [ ] **Step 1: Write `tests/test_framing.py`**

Build a `StreamReader`, `feed_data(...)`, `feed_eof()`, then `asyncio.run(read_frame(reader))`.

- `test_roundtrip_all_types`: every MsgType, with header `{"a": 1, "b": {"c": [1, 2]}}` and payloads `b""` and `b"xyz"`. The decoded frame equals the original.
- `test_prefix_layout`: `p = encode_prefix(MsgType.HELLO, {}, 5)`; `p[:2] == b"TM"`, `p[2] == 1`, `p[3] == 1`, `p[4:8] == (2).to_bytes(4, "big")`, `p[8:16] == (5).to_bytes(8, "big")`, `p[16:] == b"{}"`.
- `test_rejects_*` (each raises `ProtocolError`): bad magic `b"XX"`; version 2; type 99; header_len > `MAX_HEADER_BYTES`; payload_len > `max_payload` (pass `max_payload=10`, payload_len 11); header JSON `[1, 2]` (not a dict); header bytes `b"\xff\xfe"` (invalid UTF-8).
- `test_truncated_raises_connection_closed`: feed half a frame then EOF → `ConnectionClosed`. EOF with zero bytes → `ConnectionClosed`.
- `test_on_progress_called_per_chunk`: payload of 3 MiB → progress callback called ≥ 3 times.

- [ ] **Step 2: Write `tests/test_transport.py`** (uses `connection_pair`)

- `test_large_payload_roundtrip`: 100_000_000-byte payload arrives byte-identical.
- `test_concurrent_senders_do_not_interleave`: two tasks each send 50 frames with header `{"id": i, "who": w}` and payload `bytes([i % 256]) * 10_000`. The receiver gets 100 frames, each payload matching its header.
- `test_recv_timeout`: `recv(timeout=0.2)` with nothing sent → `TimeoutError`.
- `test_peer_close_raises`: the server side closes → client `recv()` raises `ConnectionClosed`.
- `test_send_after_peer_close_raises`: the server side closes; the client sends 1 MiB frames in a loop and gets `ConnectionClosed` within 2 s.
- `test_peer_host`: `client.peer_host == "127.0.0.1"`.

- [ ] **Step 3: Implement**

- **Sending.** `send` holds an `asyncio.Lock`, writes the prefix+header and then the payload as separate `writer.write` calls (no concatenation), then `await writer.drain()`. It maps `ConnectionResetError`, `BrokenPipeError` and `OSError` to `ConnectionClosed`.
- **Reading.** `read_frame` reads the payload into a `bytearray` in `READ_CHUNK` pieces with `readexactly`, calling `on_progress()` after the prefix and after each chunk. It maps `asyncio.IncompleteReadError` to `ConnectionClosed`.
- **Timeouts.** `recv` wraps the read in `asyncio.wait_for` when `timeout` is not None.
- **Socket options.** `Connection.__init__` sets `TCP_NODELAY` on the underlying socket (best effort).
- **Concurrency.** Only one task may call `recv` on a given `Connection` at a time; document this in the class docstring.

- [ ] **Step 4: Verify** (compile command). **User test command:** `& $PY -m pytest -q tests/test_framing.py tests/test_transport.py`

---

### Task 3: Authentication and handshake

**Files:**
- Create: `src/trainmesh/protocol/auth.py`
- Test: `tests/test_auth.py`

**Interfaces:**
- Consumes: `Connection`, `MsgType`, `HandshakeError`, `ProtocolError`, `trainmesh.__version__`.
- Produces:
  - Crypto helpers:
    - `NONCE_BYTES = 32`
    - `make_nonce() -> bytes`
    - `compute_mac(token: str, message: bytes) -> str` (hex HMAC-SHA256)
    - `verify_mac(token: str, message: bytes, mac: object) -> bool`
    - `peer_mac(token: str, generation: int, from_rank: int) -> str` (= `compute_mac(token, f"peer:{generation}:{from_rank}".encode())`)
  - Version helpers:
    - `local_versions() -> dict` with keys `python` (`"3.13"`), `torch` (`torch.__version__` without the `+local` suffix), `trainmesh`
    - `versions_mismatch(a: dict, b: dict) -> str | None` (None if compatible, else a description naming the differing keys)
  - Handshakes:
    - `async coordinator_handshake(conn, token: str, *, worker_id: int, heartbeat_interval: float, timeout: float = 10.0) -> dict` (returns the HELLO header)
    - `async worker_handshake(conn, token: str, hello: dict, *, timeout: float = 10.0) -> dict` (returns the WELCOME header)
- HELLO header from the worker: `{"versions": dict, "hostname": str, "data_port": int, "device": str, "cpu_count": int}`.

**Handshake sequence:**

| Step | Direction | Message |
|---|---|---|
| 1 | W→C | HELLO |
| 2 | C→W | CHALLENGE `{"nonce": hex}` |
| 3 | W→C | AUTH `{"mac": compute_mac(token, nonce_bytes)}` |
| 4a | C→W | On a bad MAC: ERROR `{"reason": "authentication failed"}`, then raise `HandshakeError` |
| 4b | C→W | On a version mismatch: ERROR `{"reason": "version mismatch: <details>"}`, then raise `HandshakeError` |
| 5 | C→W | WELCOME `{"worker_id": int, "heartbeat_interval": float}` |

- The worker raises `HandshakeError(reason)` whenever it receives ERROR.
- An unexpected message type on either side raises `ProtocolError`.
- Every receive uses `timeout`.

- [ ] **Step 1: Write `tests/test_auth.py`**

- `test_mac_roundtrip`: `verify_mac("t", b"n", compute_mac("t", b"n"))` is True. The wrong token, wrong message, `"zz"`, and `None` all give False.
- `test_nonce`: length 32; two calls differ.
- `test_local_versions_strip_local_suffix`: `"+" not in local_versions()["torch"]`.
- `test_versions_mismatch`: identical → None. Differing `python` → the result contains `"python"`. Differing `torch` → contains `"torch"`.
- `test_handshake_success`: over `connection_pair`, run both sides with `asyncio.gather`. The worker gets `{"worker_id": 7, "heartbeat_interval": 1.0}`; the coordinator gets a hello with `data_port == 12345`.
- `test_wrong_token_rejected`: both sides raise `HandshakeError`, and the worker's message contains `"authentication failed"`.
- `test_mac_for_other_nonce_rejected`: a hand-written fake worker answers the CHALLENGE with `compute_mac(token, b"other")` → the coordinator raises `HandshakeError`.
- `test_version_mismatch_rejected`: hello versions with `torch="0.0.1"` → both sides raise, and the reason contains `"version mismatch"`.
- `test_coordinator_times_out_on_silent_worker`: the worker connects but sends nothing; with `timeout=0.2` the coordinator raises `TimeoutError`.
- `test_peer_mac_binds_generation_and_rank`: `peer_mac("t", 1, 0)` differs from `peer_mac("t", 2, 0)` and from `peer_mac("t", 1, 1)`.

- [ ] **Step 2: Implement `auth.py`.** Verify (compile). **User test command:** `& $PY -m pytest -q tests/test_auth.py`

---

### Task 4: Sampler and gradient utilities

**Files:**
- Create: `src/trainmesh/training/sampler.py`, `src/trainmesh/training/gradients.py`
- Test: `tests/test_sampler.py`, `tests/test_gradients.py`

**Interfaces:**
- Produces:
  - **`sampler.py`:**
    - `epoch_permutation(n: int, seed: int, epoch: int) -> torch.Tensor` (int64; generator seeded with `seed * 1_000_003 + epoch`)
    - `steps_per_epoch(n: int, global_batch: int) -> int` (`n // G`; `ValueError` containing `"fewer than"` if 0)
    - `split_batch(global_batch: int, weights: Sequence[float]) -> list[int]`
    - `offsets(batch_sizes: Sequence[int]) -> list[int]`
    - `step_indices(perm: torch.Tensor, step_in_epoch: int, global_batch: int, offset: int, batch_size: int) -> torch.Tensor`
  - **`gradients.py`:**
    - `param_count(params) -> int`
    - `flatten_grads(params) -> torch.Tensor` (fp32, CPU, contiguous; a None grad contributes zeros)
    - `assign_flat_grads(params, flat) -> None`
    - `flatten_params(params) -> torch.Tensor`
    - `assign_flat_params(params, flat) -> None` (under `torch.no_grad()`, `copy_`)
    - `tensor_to_bytes(t) -> bytes`
    - `bytes_to_tensor(data: bytes | bytearray | memoryview) -> torch.Tensor` (fp32, writable copy)
    - Size mismatch in either assign function → `ValueError`.

**`split_batch` algorithm (largest remainder, each ≥ 1):**
1. `ValueError` if `G < len(weights)` or any weight ≤ 0.
2. Compute `raw_i = G * w_i / sum(w)`, then `b_i = floor(raw_i)`.
3. Give the remaining `G - sum(b)` units, one each, to the largest fractional parts (ties → lower index).
4. While some `b_i == 0`: take 1 from the largest `b` (ties → lower index) and give it to that `b_i`.

- [ ] **Step 1: Write tests**

`test_sampler.py`:
- Permutation: deterministic for the same `(n, seed, epoch)`; different for epoch 0 vs 1; sorted equals `arange(n)`.
- `steps_per_epoch(1000, 256) == 3`; `steps_per_epoch(100, 256)` raises with `"fewer than"`.
- `split_batch`:
  - `(256, [1, 1, 1, 1]) == [64] * 4`
  - `(10, [1, 1, 1]) == [4, 3, 3]`
  - `(5, [100, 1]) == [4, 1]`
  - `(3, [1, 1, 1, 1])` raises `ValueError`
  - Property test: 200 random weight lists (seeded) → the sum is always `G`, and every element ≥ 1.
- `offsets([4, 3, 3]) == [0, 4, 7]`.
- `test_step_slices_disjoint_and_cover`: with `b = [4, 3, 3]`, `G = 10`, step 2, the concatenated slices equal `perm[20:30]`.

`test_gradients.py`:
- Flatten/assign round trip for params with shapes `[3, 4]` and `[4]`.
- A None grad gives zeros.
- Size mismatch → `ValueError`.
- Bytes round trip is equal, and the result is writable (`t.add_(1)` raises no error or warning).
- **`test_weighted_sum_equals_full_batch_gradient`:**
  - `torch.manual_seed(0)`; model `Sequential(Linear(8, 16), ReLU(), Linear(16, 3))`; `x = randn(32, 8)`; `y = randint(0, 3, (32,))`; `CrossEntropyLoss()` (mean).
  - `g_full` = flattened grad of the full batch.
  - For `b = [8, 8, 8, 8]` and `b = [10, 9, 7, 6]`: `sum((b_i / 32) * grad_i over consecutive slices)` is allclose to `g_full` with `atol=1e-6`.
  - Also: for `[10, 9, 7, 6]`, the plain mean of `grad_i` is NOT allclose to `g_full` (`atol=1e-6`).

- [ ] **Step 2: Implement.** Verify (compile). **User test command:** `& $PY -m pytest -q tests/test_sampler.py tests/test_gradients.py`

---

### Task 5: JobSpec, checkpoints, metrics logger, test helpers

**Files:**
- Create: `src/trainmesh/training/jobspec.py`, `src/trainmesh/coordinator/checkpoint.py`, `src/trainmesh/monitor/metrics.py`, `tests/helpers.py`
- Test: `tests/test_jobspec.py`, `tests/test_checkpoint.py`, `tests/test_metrics.py`

**Interfaces:**
- Consumes: `TrainConfig`.
- Produces:
  - **`jobspec.py`:**
    - `@dataclass class JobSpec: model: nn.Module; dataset: Any; loss_fn: Callable; optimizer_fn: Callable; config: TrainConfig`
    - `dumps_job(job: JobSpec) -> bytes`
    - `loads_job(data: bytes) -> JobSpec`
    - `build_dataset(obj) -> Dataset`
  - **`checkpoint.py`:**
    - `state_to_bytes(obj) -> bytes` (`torch.save` into `BytesIO`)
    - `bytes_to_state(data) -> Any` (`torch.load(BytesIO, map_location="cpu", weights_only=True)`)
    - `@dataclass class Checkpoint: global_step: int; model_state: dict; optimizer_state: dict | None`
    - `save_checkpoint(directory: Path, ckpt: Checkpoint, keep: int = 2) -> Path`
    - `load_latest_checkpoint(directory: Path) -> Checkpoint | None`
  - **`metrics.py`:**
    - `class MetricsLogger` with `__init__(path: Path)`, `log(event: str, **fields) -> None`, `close()`; usable as a context manager
    - `read_metrics(path: Path) -> list[dict]`
  - **`tests/helpers.py`:**
    - `class TinyNet(nn.Module)`: `Linear(8, 16)` → ReLU → `Linear(16, 3)`; `__init__(seed: int = 0)` seeds before creating layers
    - `make_dataset(n: int = 256, seed: int = 0) -> TensorDataset`: `x = randn(n, 8)`; `y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()`
    - `make_job(strategy="ring", dataset=None, **config_overrides) -> JobSpec`: `TinyNet(0)`; `dataset or make_dataset()` passed as an object; `nn.CrossEntropyLoss()`; `lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9)`; `TrainConfig(**{"global_batch_size": 32, "checkpoint_every": 4, **config_overrides}, strategy=strategy)` (overrides may replace the defaults without duplicate-kwarg errors)

**Rules:**
- **`dumps_job` by-value registration.** Collect the modules of `type(m)` for every `m` in `job.model.modules()`, of `type(job.loss_fn)` (or the function itself), of `job.dataset` when it is a function or class, and of `job.optimizer_fn`. Skip a module if:
  - its top-level name is in `sys.stdlib_module_names`;
  - it starts with `torch`, `torchvision`, `numpy`, `cloudpickle` or `trainmesh`;
  - it is `__main__` or `builtins`;
  - it is not in `sys.modules`.

  Then `cloudpickle.register_pickle_by_value(mod)` for each, dump in `try`, and unregister them all in `finally`.
- **`build_dataset`.** A `torch.utils.data.Dataset` instance is returned as-is. Otherwise, if the object is callable, call it; the result must have `__len__` and `__getitem__`, else `TypeError`. Anything else → `TypeError`.
- **Checkpoint files.**
  - Name: `ckpt-{global_step:08d}.pt`, containing `{"global_step", "model_state", "optimizer_state"}`.
  - Write to `.ckpt-{step:08d}.pt.tmp`, then `os.replace` it into place.
  - Prune to the `keep` highest steps.
  - `load_latest_checkpoint` returns None if the directory is missing or empty.
- **Metrics lines.** `{"ts": time.time(), "event": event, **fields}`, one JSON object per line. Flush after each line; guard with a `threading.Lock`; create parent directories.

- [ ] **Step 1: Write tests**

`test_jobspec.py`:
- **`test_roundtrip_in_fresh_interpreter`:**
  1. `data = dumps_job(make_job())`.
  2. Run `subprocess.run([sys.executable, "-c", "import sys; from trainmesh.training.jobspec import loads_job; j = loads_job(sys.stdin.buffer.read()); print(type(j.model).__name__, len(j.dataset))"], input=data, cwd=tmp_path, env=<copy of os.environ without PYTHONPATH>, capture_output=True, timeout=120)`.
  3. stdout is `"TinyNet 256"`.
- `test_registration_undone`: after `dumps_job`, `"tests.helpers"` is not among the names in `cloudpickle.list_registry_pickle_by_value()`.
- `test_build_dataset`: an instance is returned as-is; a callable is called; `build_dataset(42)` and `build_dataset(lambda: 42)` raise `TypeError`.

`test_checkpoint.py`:
- Save steps 1, 2, 3 with `keep=2` → only `ckpt-00000002.pt` and `ckpt-00000003.pt` exist, and no `*.tmp` remains.
- `load_latest` returns step 3, with tensors equal to the saved ones.
- An empty or missing directory → None.
- `bytes_to_state(pickle.dumps(Evil()))` (a custom class) raises `pickle.UnpicklingError`.

`test_metrics.py`:
- Log 3 events → `read_metrics` returns 3 dicts with `ts`, `event` and the fields.
- 4 threads × 100 logs → 400 parseable lines.

- [ ] **Step 2: Implement.** Verify (compile). **User test command:** `& $PY -m pytest -q tests/test_jobspec.py tests/test_checkpoint.py tests/test_metrics.py`

---

### Task 6: Ring all-reduce, ring links, peer connections

**Files:**
- Create: `src/trainmesh/worker/ring.py`, `src/trainmesh/worker/peers.py`
- Modify: `tests/fakes.py` (add `QueueLink`, `make_queue_ring(n) -> list[QueueLink]`)
- Test: `tests/test_ring.py`

**Interfaces:**
- Consumes: `Connection`, `open_connection`, `serve`, `MsgType`, `peer_mac`/`verify_mac`, `tensor_to_bytes`/`bytes_to_tensor`, `ProtocolError`.
- Produces:
  - **`ring.py`:**
    - `class RingLink(Protocol)` with `async send(header: dict, payload) -> None` and `async recv() -> tuple[dict, bytes]`
    - `async ring_allreduce(flat: torch.Tensor, *, rank: int, world_size: int, link: RingLink | None, step: int, generation: int) -> torch.Tensor` (sums in place and returns `flat`; `world_size == 1` returns immediately)
    - `class RingPeerLink(RingLink)` with `__init__(right: Connection, left: Connection, timeout: float)`; `close()` is async
  - **`peers.py`:**
    - `class PeerServer` with:
      - `async start(host: str, port: int, token: str) -> int` (returns the actual port)
      - `async accept_left(generation: int, expected_rank: int, timeout: float) -> Connection`
      - `async close()`
    - `async connect_right(host: str, port: int, *, token: str, generation: int, my_rank: int, timeout: float) -> Connection`
    - `async build_ring_link(server: PeerServer, peers: list[list | tuple], *, rank: int, generation: int, token: str, timeout: float) -> RingPeerLink | None`

**Algorithm** (spec §8.2; send and receive MUST run concurrently via `asyncio.gather`):

```
chunks = torch.tensor_split(flat, world_size)      # views; empty chunks allowed
for s in range(world_size - 1):                    # reduce-scatter
    si, ri = (rank - s) % N, (rank - s - 1) % N
    send header {"gen": generation, "step": step, "phase": "rs", "s": s, "chunk": si}, payload chunks[si]
    receive; expect header with phase "rs", same s, chunk == ri → chunks[ri] += incoming
for s in range(world_size - 1):                    # all-gather
    si, ri = (rank + 1 - s) % N, (rank - s) % N
    phase "ag"; chunks[ri].copy_(incoming)
```

- Any header mismatch (`gen`, `step`, `phase`, `s`, `chunk`) or a wrong incoming element count → `ProtocolError`.
- `RingPeerLink.send` sends `RING_CHUNK` on `right`. `recv` calls `left.recv(timeout)`; a non-RING_CHUNK frame → `ProtocolError`.

**Peer handshake:**
- `connect_right` retries `open_connection` every 0.5 s until `timeout`, then sends PEER_HELLO `{"gen", "from_rank", "mac": peer_mac(token, gen, from_rank)}`.
- `PeerServer`'s handler reads one frame (timeout 10 s). If it is a valid PEER_HELLO with a correct MAC, it enqueues `(gen, from_rank, conn)`; otherwise it closes the connection.
- `accept_left` takes items from the queue until it finds `gen == generation` and `from_rank == expected_rank`, closing non-matching connections. It raises `TimeoutError` after `timeout`.
- `build_ring_link`:
  - `world_size == len(peers)`; returns None if 1.
  - Right neighbour = `peers[(rank + 1) % N]`; left expected rank = `(rank - 1) % N`.
  - Runs `connect_right` and `accept_left` concurrently.

- [ ] **Step 1: Write `tests/test_ring.py`**

- **`test_allreduce_queue_links`:** parametrize N in `1..5`, L in `[1, 3, 7, 10, 1001]`.
  - Rank r's input is `torch.arange(L, dtype=float32) * (r + 1)`.
  - Run all ranks with `asyncio.gather` over `make_queue_ring(N)`.
  - Every result equals `arange(L) * N * (N + 1) / 2`, and all ranks' results are `torch.equal` to each other.
- `test_header_mismatch_raises`: a fake link returns a header with the wrong `chunk` → `ProtocolError`.
- **`test_tcp_ring_three_workers_large_buffer`:**
  - Three `PeerServer`s on `127.0.0.1:0`; `build_ring_link` for each concurrently.
  - All-reduce `L = 4_000_000` inside `asyncio.wait_for(..., 60)`.
  - The result equals the sum. This is the deadlock check.
- `test_tcp_ring_two_workers`: same with N=2 and L=1001.
- `test_bad_peer_token_rejected`: a peer connects with a MAC computed from the wrong token → `accept_left(..., timeout=1.0)` raises `TimeoutError`.

- [ ] **Step 2: Implement.** Verify (compile). **User test command:** `& $PY -m pytest -q tests/test_ring.py`

---

### Task 7: Planner and synchronous parameter server

**Files:**
- Create: `src/trainmesh/coordinator/planner.py`, `src/trainmesh/coordinator/param_server.py`
- Test: `tests/test_planner.py`, `tests/test_param_server.py`

**Interfaces:**
- Consumes: `TrainConfig`, `split_batch`, `offsets`, `steps_per_epoch`, the gradients utilities.
- Produces:
  - **`planner.py`:**
    - `@dataclass(frozen=True) class WorkerInfo: worker_id: int; host: str; data_port: int`
    - `@dataclass class Plan` with fields `generation, world_size, worker_ids, peers, batch_sizes, offsets, steps_per_epoch, total_steps, start_step, global_batch, seed, strategy, checkpoint_every, step_timeout`, and method `for_rank(rank: int) -> dict`
    - `make_plan(workers: Sequence[WorkerInfo], dataset_len: int, config: TrainConfig, *, start_step: int = 0, generation: int = 1) -> Plan`
  - **`param_server.py`:**
    - `class SyncParamServer` with:
      - `__init__(model: nn.Module, optimizer: torch.optim.Optimizer)`
      - `apply(grads: Sequence[torch.Tensor]) -> torch.Tensor` (sums in rank order, assigns `p.grad`, runs `optimizer.step()`, returns `flatten_params`)
      - `flat_params() -> torch.Tensor`
    - A wrong grad size → `ValueError`.
- **`for_rank` keys, exactly:** `generation, rank, world_size, peers (list of [host, port]), batch_size, offset, global_batch, steps_per_epoch, start_step, total_steps, seed, strategy, checkpoint_every, step_timeout`.
- **Rules:**
  - Workers are sorted by `worker_id` (rank = position).
  - `batch_sizes = split_batch(G, [1.0] * N)`.
  - `total_steps = epochs * spe`, capped at `max_steps` when set.
- **Errors** (`ValueError`):
  - empty workers;
  - `G < N` (message contains `"global_batch_size"`);
  - `dataset_len < G` (message contains `"fewer than"`);
  - `start_step >= total_steps` (message contains `"already complete"`).

- [ ] **Step 1: Write tests**

- `test_make_plan_three_workers`:
  - Workers passed unsorted, ids `[2, 0, 1]`; `dataset_len = 1000`; `TrainConfig(global_batch_size=256, epochs=2)`.
  - Expect `steps_per_epoch == 3`, `total_steps == 6`, `batch_sizes == [86, 85, 85]`, `offsets == [0, 86, 171]`, `worker_ids == [0, 1, 2]`.
  - `for_rank(1)` has exactly the listed keys, with `batch_size == 85` and `offset == 86`, and `json.dumps` succeeds on it.
- `test_max_steps_caps`: `max_steps=4` → `total_steps == 4`.
- `test_make_plan_errors`: each of the four error cases, matched by message.
- `test_param_server_sgd`:
  - SGD with `lr=1.0` and no momentum on `TinyNet`.
  - `p0 = flatten_params`; `g1 = full(n, 0.5)`, `g2 = full(n, 0.25)`.
  - `apply([g1, g2])` returns `p0 - 0.75`, equal to `flat_params()` (`allclose`, `atol=1e-6`).
- `test_param_server_bad_size`: a grad of size `n - 1` → `ValueError`.

- [ ] **Step 2: Implement.** Verify (compile). **User test command:** `& $PY -m pytest -q tests/test_planner.py tests/test_param_server.py`

---

### Task 8: Worker runtime, Comm interface, training loop

**Files:**
- Create: `src/trainmesh/worker/runtime.py`, `src/trainmesh/worker/comm.py` (Protocol only in this task), `src/trainmesh/worker/loop.py`
- Modify: `tests/fakes.py` (add `LocalCommGroup` and `LocalComm`)
- Test: `tests/test_runtime.py`, `tests/test_loop.py`

**Interfaces:**
- Consumes: `make_plan`/`Plan.for_rank`, `epoch_permutation`, `step_indices`, the gradients utilities, `state_to_bytes`, `Aborted`.
- Produces:
  - **`runtime.py`:** `class AsyncRunner` with:
    - `__init__(name: str = "trainmesh-io")`
    - `start()`
    - `run(coro, timeout: float | None = None) -> Any`
    - `submit(coro) -> concurrent.futures.Future`
    - `stop()` (idempotent)
    - property `loop`
    - context-manager support
  - **`comm.py`:** `class Comm(Protocol)` with attributes `rank: int`, `world_size: int`, `generation: int` and methods:
    - `allreduce_sum(step: int, flat: Tensor) -> Tensor`
    - `ps_step(step: int, flat_grad: Tensor) -> Tensor`
    - `report(metrics: dict) -> None`
    - `send_checkpoint(global_step: int, state: bytes, final: bool) -> None`
  - **`loop.py`:**
    - `@dataclass class StepContext: model: nn.Module; optimizer: Optimizer | None; loss_fn: Callable; dataset: Dataset; plan: dict; device: torch.device`
    - `checkpoint_due(steps_done: int, every: int, total: int) -> bool` (= `steps_done % every == 0 or steps_done == total`)
    - `load_batch(dataset, indices: Tensor, device) -> tuple[Tensor, Tensor]` (uses `torch.utils.data.default_collate`; anything other than (input, target) pairs → `TypeError` containing `"(input, target)"`)
    - `run_steps(ctx: StepContext, comm: Comm) -> None`
  - **`tests/fakes.py`:** `LocalCommGroup(world_size)` with `.comm(rank) -> LocalComm`. `LocalComm.allreduce_sum` uses `threading.Barrier`: every rank deposits its flat; after the barrier, each computes the sum over ranks 0..N-1 in order; a second barrier follows. `ps_step` raises `NotImplementedError`. `report` and `send_checkpoint` append to lists.

**`run_steps`, for each `g` in `range(plan["start_step"], plan["total_steps"])`:**
1. **Pick the batch.** `epoch, s = divmod(g, spe)`; cache the permutation per epoch; take the indices with `step_indices`; `x, y = load_batch(...)`.
2. **Forward and backward** (time this as `compute_ms`). `model.train()`; zero grads with `set_to_none=True` (the optimizer if present, else the model); `loss = loss_fn(model(x), y)`; `loss.backward()`.
3. **Scale.** `flat = flatten_grads(params) * (batch_size / global_batch)`.
4. **Communicate** (time this as `comm_ms`).
   - Ring: `assign_flat_grads(params, comm.allreduce_sum(g, flat))`, then `optimizer.step()`.
   - PS: `assign_flat_params(params, comm.ps_step(g, flat))`.
5. **Report.** `comm.report({"global_step": g, "loss": float(loss), "batch_size": b, "compute_ms": ..., "comm_ms": ..., "step_ms": ...})`. `step_ms` covers the whole step, including batch loading.
6. **Checkpoint.** If `rank == 0` and `checkpoint_due(g + 1, every, total)`: `comm.send_checkpoint(g + 1, state_to_bytes({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict() if optimizer else None}), final=(g + 1 == total))`.

- [ ] **Step 1: Write tests**

`test_runtime.py`:
- `run` returns a coroutine's value.
- An exception inside propagates.
- `run(asyncio.sleep(5), timeout=0.1)` raises `TimeoutError`.
- `stop()` twice is fine.

`test_loop.py` (plans from `make_plan` over fake `WorkerInfo`s; dataset `make_dataset(256)`; `G = 32`; ring; SGD with `lr=0.1` and `momentum=0.9`):
- **`test_four_workers_match_one_worker`:**
  - Run N=1, then N=4 (threads + `LocalCommGroup`), each rank with its own `TinyNet(0)` and its own optimizer, `max_steps=6`.
  - Every rank's final `flatten_params` is allclose to the N=1 result with `atol=1e-5`.
- `test_uneven_batches_match_one_worker`: same, but override `plan["batch_size"]`/`plan["offset"]` per rank with `split_batch(32, [4, 3, 2, 1])` and `offsets(...)` → allclose `atol=1e-5`.
- `test_rank0_checkpoints`: `checkpoint_every=2`, `total=5`, N=2 → rank 0 recorded `(2, False)`, `(4, False)`, `(5, True)`; rank 1 recorded none.
- `test_reports_every_step`: `start_step=3`, `total=6` → reported `global_step`s are `[3, 4, 5]`, each with the 6 keys.
- `test_bad_dataset_item`: a dataset returning a single tensor → `TypeError` matching `"(input, target)"`.

- [ ] **Step 2: Implement.** Verify (compile). **User test command:** `& $PY -m pytest -q tests/test_runtime.py tests/test_loop.py`

---

### Task 9: Worker control channel, NetComm, run_worker

**Files:**
- Create: `src/trainmesh/worker/control.py`, `src/trainmesh/worker/agent.py`
- Modify: `src/trainmesh/worker/comm.py` (add `NetComm`); `tests/helpers.py` (add thread-worker helper)
- Test: `tests/test_worker_agent.py`

**Interfaces:**
- Consumes: the Task 2–8 interfaces.
- Produces:
  - **`control.py`:** `class ControlChannel` with:
    - `@classmethod async connect(cls, host, port, *, token, hello: dict, connect_timeout: float) -> ControlChannel`
    - `start() -> None`
    - `async send(type, header=None, payload=b"")`
    - `async next(kind: str, timeout: float | None) -> Frame` (`kind` is `"job" | "plan" | "params"`)
    - `async wait_done(timeout: float) -> None`
    - `async guarded(coro) -> Any`
    - `set_progress(generation: int, step: int)`
    - `async close()`
    - attributes `worker_id`, `heartbeat_interval`, `abort_reason: str | None`
  - **`comm.py`:** `class NetComm(Comm)` with `__init__(runner: AsyncRunner, control: ControlChannel, plan: dict, link: RingPeerLink | None)`.
  - **`agent.py`:**
    - `@dataclass class WorkerOptions: host: str; port: int; token: str; data_host: str = "0.0.0.0"; data_port: int = 29501; device: str = "cpu"; connect_timeout: float = 30.0; job_timeout: float = 3600.0`
    - `run_worker(opts: WorkerOptions) -> int` (0 = DONE, 1 = any failure; blocking)
  - **`tests/helpers.py`:** `start_thread_workers(n, port, token, **opts) -> ThreadWorkers` with `.join(timeout=60) -> list[int]` (exit codes). Workers use `data_host="127.0.0.1"` and `data_port=0`. Threads are named `f"tm-worker-{i}"`, so tests can give individual workers different behaviour.

**ControlChannel behaviour:**
- **Connect.** Retry `open_connection` every 1 s until `connect_timeout`. On expiry raise `ConnectionError(f"could not reach coordinator at {host}:{port} after {connect_timeout}s")`. Then `worker_handshake`.
- **Reader task** (started by `start()`), dispatching on message type:
  - JOB_SPEC → job queue
  - PLAN → plan queue
  - PARAMS → params queue
  - DONE → done event
  - ABORT/ERROR → abort with `header["reason"]`
  - any other type → abort with `"protocol error: unexpected <type>"`
  - `ConnectionClosed`/`ProtocolError` → abort with `"lost connection to coordinator"`, unless DONE was already received
- **Abort.** Sets `abort_reason`, sets the abort event, and wakes every waiter.
- **Heartbeat task.** Every `heartbeat_interval` (from WELCOME), sends HEARTBEAT `{"gen", "step"}` (values from `set_progress`). Stops on `ConnectionClosed`.
- **`next`.** Races the queue get against abort (→ `Aborted(reason)`); `TimeoutError` on timeout.
- **`guarded(coro)`.** Runs `coro` as a task and races it against the abort event. If abort fires first, it cancels the task and raises `Aborted(reason)`; the coro's own exceptions propagate.

**NetComm:**
- **`allreduce_sum`.** `runner.run(control.guarded(ring_allreduce(...)))`. On `TimeoutError`, `ConnectionClosed` or `ProtocolError`: best-effort send COMM_FAILURE `{"reason"}`, then raise `Aborted(f"ring failure at step {step}: {e!r}")`.
- **`ps_step`.** Send GRAD_PUSH `{"gen", "step"}` with payload `tensor_to_bytes(flat_grad)`. Then `next("params", timeout=step_timeout)`. The reply header must have `kind == "step"` and the same `step` (else `ProtocolError`). Return `bytes_to_tensor(payload)`.
- **`report`.** Send METRICS `{"gen", **metrics}` and call `set_progress`.
- **`send_checkpoint`.** Send CKPT_STATE `{"gen", "global_step", "final"}` with payload `state`.
- **Blocking sends.** Every send blocks via `runner.run(..., timeout=step_timeout)`.

**`run_worker` lifecycle** (spec choreography; `runner = AsyncRunner()` started first):
1. **Data server.** `PeerServer().start(data_host, data_port, token)` → actual port.
2. **Connect.** `ControlChannel.connect(...)` with hello `{"versions": local_versions(), "hostname": socket.gethostname(), "data_port": <actual>, "device": opts.device, "cpu_count": os.cpu_count()}`, then `start()`.
3. **Job.** `next("job", job_timeout)` → `loads_job(payload)` → `build_dataset(job.dataset)` → send READY `{"dataset_len": len(ds)}`.
4. **Plan.** `next("plan", job.config.ready_timeout + 60)` → plan dict.
5. **Initial state.**
   - `next("params", step_timeout)` with `kind == "init"` → `bytes_to_state` → `model.load_state_dict(state["model_state"])`.
   - Ring mode: `optimizer = job.optimizer_fn(model.parameters())`, plus `load_state_dict(state["optimizer_state"])` if it is not None.
   - PS mode: `optimizer = None`.
   - Move the model to `torch.device(opts.device)`.
6. **Ring link.** Ring mode only: `build_ring_link(server, plan["peers"], rank=..., generation=..., token=..., timeout=step_timeout)`.
7. **Train.** `run_steps(StepContext(...), NetComm(...))`.
8. **Finish.** `wait_done(step_timeout)` → return 0.
9. **Failure exits.**
   - `Aborted`, `HandshakeError`, `ConnectionError` or `TimeoutError` → log the reason, return 1.
   - Any other exception → `logger.exception`, best-effort send ERROR `{"reason": f"{type(e).__name__}: {e}"}`, return 1.
10. **Cleanup** (`finally`): close the ring link, control channel and data server; stop the runner.

- [ ] **Step 1: Write `tests/test_worker_agent.py`**

The tests use a scripted fake coordinator written in the test file. It is an async function serving on `127.0.0.1:0` that uses `coordinator_handshake`, sends JOB_SPEC built from `dumps_job(make_job(...))`, and so on. `run_worker` runs in a `threading.Thread`; the fake coordinator runs in `asyncio.run` on the main thread. Every wait is bounded (`wait_for` ≤ 30 s).

- **`test_ring_world1_completes`:** plan for world 1, `total_steps=4`, `checkpoint_every=2`.
  - The fake receives METRICS `global_step`s `[0, 1, 2, 3]`.
  - It receives CKPT_STATE at `global_step` 2 (final False) and 4 (final True); the final payload's `bytes_to_state(...)["model_state"]` has TinyNet's keys.
  - The fake sends DONE; `run_worker` returns 0.
- `test_ps_world1_completes`: the fake answers each GRAD_PUSH (steps 0..3 in order) with PARAMS `{"kind": "step", "step": g}`, computed with `SyncParamServer` → `run_worker` returns 0.
- `test_abort_mid_run_exits_1`: the fake sends ABORT `{"reason": "test"}` after the first METRICS → returns 1 within 10 s.
- `test_unreachable_coordinator_exits_1`: get a free port (bind and close); `connect_timeout=1.5` → returns 1 in under 5 s.
- `test_wrong_token_exits_1`: the fake uses a different token → returns 1.
- `test_bad_dataset_reports_error`: the job's dataset yields single tensors → the fake receives ERROR whose reason contains `"(input, target)"`; returns 1.

- [ ] **Step 2: Implement.** Verify (compile). **User test command:** `& $PY -m pytest -q tests/test_worker_agent.py`

---

### Task 10: Coordinator registry (accept, handshake, liveness, routing)

**Files:**
- Create: `src/trainmesh/coordinator/registry.py`
- Test: `tests/test_registry.py`

**Interfaces:**
- Consumes: `serve`, `coordinator_handshake`, `WorkerInfo`, `TrainingAborted`.
- Produces:
  - `@dataclass class WorkerHandle` with fields `worker_id`, `conn`, `host`, `data_port`, `hostname`, `last_seen: float`, `ready_q`, `grad_q`, `ckpt_q` (`asyncio.Queue`), `alive: bool = True`, and method `info() -> WorkerInfo`.
  - `class Registry` with:
    - `__init__(*, token, heartbeat_interval, dead_after, on_metrics: Callable[[WorkerHandle, dict], None])`
    - `async start(host, port) -> int`
    - property `workers -> list[WorkerHandle]` (alive, sorted by id)
    - `async wait_for_workers(n: int, timeout: float | None = None) -> list[WorkerHandle]`
    - `close_registration() -> None`
    - `fail(reason: str) -> None`
    - `failure_reason: str | None`
    - `async wait_or_fail(aw, timeout: float | None = None)`
    - `async broadcast(type, header=None, payload=b"", workers=None) -> None`
    - `async close() -> None`

**Behaviour:**
- **Accept.** Worker ids are assigned in accept order starting at 0. `coordinator_handshake` runs with `timeout=10`; a failed handshake is logged as a warning, the connection is closed, and the registry keeps running.
- **After `close_registration()`.** New connections get ERROR `{"reason": "job already running"}` and are closed.
- **Reader per worker.**
  - Any received frame (and every `on_progress` tick) updates `last_seen`.
  - Routing: HEARTBEAT → nothing; READY → `ready_q`; METRICS → `on_metrics`; GRAD_PUSH → `grad_q`; CKPT_STATE → `ckpt_q`.
  - COMM_FAILURE/ERROR → `fail(f"worker {id} ({hostname}): {reason}")`.
  - Any other type → `fail("protocol error ...")`.
  - `ConnectionClosed`/`ProtocolError` → treated as worker loss.
- **Worker loss.** Before `close_registration`: drop the worker (`alive = False`, removed from `workers`). After: `fail(f"worker {id} ({hostname}) disconnected")`.
- **Monitor.** Runs every `min(0.5, heartbeat_interval / 2)`. A worker with `now - last_seen > dead_after` is lost. Before closing registration it is dropped; after, `fail(f"worker {id} ({hostname}) stopped responding (no heartbeat for {dead_after}s)")`.
- **`fail`.** The first reason wins; it sets the failure event.
- **`wait_or_fail`.** Races `aw` against the failure event (→ `TrainingAborted(reason)`) and the timeout (→ `TimeoutError`).
- **`wait_for_workers`.** Returns the first `n` alive workers once at least `n` are registered; `TimeoutError` with `"only k of n workers joined"`.
- **`broadcast`.** Best effort: per-worker errors are ignored.

- [ ] **Step 1: Write `tests/test_registry.py`**

Fake workers use `worker_handshake` plus an optional heartbeat loop. Registry: `heartbeat_interval=0.2`, `dead_after=1.0`, `127.0.0.1:0`.

- `test_two_workers_register`: `wait_for_workers(2)` → ids `[0, 1]`, `host == "127.0.0.1"`, `data_port` taken from the hello.
- `test_wrong_token_rejected_then_valid_worker_registers`: the bad worker gets `HandshakeError`; then a valid one joins → `wait_for_workers(1)` returns it.
- `test_join_after_close_rejected`: the late worker receives ERROR `"job already running"`.
- `test_silent_worker_fails_job_after_close`: after `close_registration()`, a silent worker → `wait_or_fail(asyncio.sleep(10))` raises `TrainingAborted` within 3 s, with a reason containing `"worker 0"`.
- `test_silent_worker_dropped_before_close`: the worker goes silent before close → after 2 s, `workers == []` and `failure_reason is None`.
- `test_heartbeating_worker_stays_alive`: a worker sending HEARTBEAT every 0.2 s is still in `workers` after 2.5 s.
- `test_routing`: READY, GRAD_PUSH and CKPT_STATE land on the right queues; METRICS calls `on_metrics`; COMM_FAILURE `{"reason": "x"}` → `failure_reason` contains `"x"`.

- [ ] **Step 2: Implement.** Verify (compile). **User test command:** `& $PY -m pytest -q tests/test_registry.py`

---

### Task 11: Coordinator job orchestration

**Files:**
- Create: `src/trainmesh/coordinator/server.py`
- Test: `tests/test_coordinator.py`

**Interfaces:**
- Consumes: `Registry`, `make_plan`, `SyncParamServer`, `dumps_job`, `build_dataset` (not used by the coordinator: datasets live on workers), the checkpoint helpers, `MetricsLogger`, the gradients utilities, `checkpoint_due` (from `worker/loop.py`).
- Produces: `class Coordinator` with:
  - `__init__(job: JobSpec, *, host: str, port: int, token: str, min_workers: int, run_dir: Path, resume: Checkpoint | None = None, join_timeout: float | None = None, on_listening: Callable[[int], None] | None = None)`
  - `async run() -> nn.Module`

**`run()` phases** (spec choreography):
1. **Start.** `MetricsLogger(run_dir / "metrics.jsonl")`; `port = await registry.start(host, port)`; call `on_listening(port)`; log INFO `"listening on {host}:{port}; waiting for {min_workers} worker(s)"` (never the token).
2. **Workers.** `wait_for_workers(min_workers, join_timeout)`; `close_registration()`; log `worker_joined` for each.
3. **Job.** Broadcast JOB_SPEC with `dumps_job(job)`.
4. **Readiness.** Gather READY from every worker with `wait_or_fail(q.get(), ready_timeout)`. If the lengths differ, broadcast ERROR and raise `ValueError(f"dataset length mismatch: worker {a} has {x} samples, worker {b} has {y}")`.
5. **Plan.** `make_plan(..., start_step=resume.global_step if resume else 0)`. On `ValueError`, broadcast ERROR `{"reason": str(e)}` and re-raise. Send each worker PLAN `for_rank(r)`. Log `run_start` `{strategy, world_size, global_batch, steps_per_epoch, total_steps, start_step, dataset_len, config}`.
6. **Initial state.**
   - Load `resume.model_state` into `job.model` if resuming.
   - PS mode: `optimizer = job.optimizer_fn(job.model.parameters())`, loading `resume.optimizer_state` if present; `ps = SyncParamServer(job.model, optimizer)`.
   - Broadcast PARAMS `{"kind": "init"}` with payload `state_to_bytes({"model_state": job.model.state_dict(), "optimizer_state": resume.optimizer_state if (ring and resume) else None})`.
7. **Ring loop.** Repeatedly `wait_or_fail(rank0.ckpt_q.get())` with no timeout (liveness comes from heartbeats).
   - Each state: `save_checkpoint(run_dir / "checkpoints", Checkpoint(global_step, model_state, optimizer_state))` and log `checkpoint`.
   - Stop after `final`, then `job.model.load_state_dict(final model_state)`.
8. **PS loop.** For `g` in `range(start, total)`:
   1. Gather `grad_q.get()` from all ranks concurrently via `wait_or_fail(..., step_timeout)`.
   2. Check `header["step"] == g`, else fail with a protocol error.
   3. `flat = await loop.run_in_executor(None, ps.apply, grads)`.
   4. Send PARAMS `{"kind": "step", "step": g}` to all with `asyncio.gather`.
   5. If `checkpoint_due(g + 1, ...)`: wait for rank 0's CKPT_STATE (`step_timeout`); copy its buffers into `job.model` (for each `name, buf` in `named_buffers()`: `buf.copy_(state["model_state"][name])`); save `Checkpoint(g + 1, job.model.state_dict(), optimizer.state_dict())`.
9. **Done.** Broadcast DONE; log `run_end` `{steps, total_time_s}`; return `job.model` (on CPU).
10. **Failure.** On `TrainingAborted`: broadcast ABORT `{"reason"}` and re-raise with `last_checkpoint` set to the newest checkpoint path or None.
11. **Cleanup** (`finally`): `registry.close()`; close the logger.

**`on_metrics` callback:**
- Logs a `step` event with `worker_id` and the header fields.
- Accumulates per `global_step`. When all `world_size` workers have reported a step, it logs `step_summary` `{global_step, loss: sum(loss_i * b_i) / G, step_ms: max, compute_ms: max, comm_ms: max}`.
- Logs INFO every 10 steps and at the last step.

- [ ] **Step 1: Write `tests/test_coordinator.py`**

Thread workers via `start_thread_workers`; the coordinator runs under `asyncio.run(asyncio.wait_for(coord.run(), 120))`; `on_listening` starts the workers. Configs use `heartbeat_interval=0.2`, `dead_after=2.0`, `run_dir=tmp_path`.

- **`test_ring_two_workers_trains`:** `make_job("ring", epochs=2)` → 16 steps.
  - The returned params differ from `TinyNet(0)`'s.
  - `metrics.jsonl` has `run_start`, 16 `step_summary` events, and `run_end`.
  - The checkpoints directory holds exactly `ckpt-00000016.pt` and `ckpt-00000012.pt`.
  - Exit codes are `[0, 0]`.
- `test_ps_two_workers_trains`: same with `"ps"`.
- **`test_ring_three_matches_one`:** `max_steps=8`; ring N=3 vs N=1 → final params allclose with `atol=1e-5`.
- `test_ps_two_matches_one`: same for PS with N=2 vs N=1.
- **`test_resume_matches_straight_run`:**
  1. Run A: N=1, `max_steps=6`, `checkpoint_every=3`.
  2. Run B: `load_latest_checkpoint` (step 6) → a new Coordinator with `resume=ckpt` and `max_steps=10`. Its first `step_summary` `global_step` is 6.
  3. Run C: straight 10 steps.
  4. B's final params are allclose to C's (`atol=1e-5`).
- `test_dataset_length_mismatch_aborts`: the job dataset is a module-level factory returning `make_dataset(256)` when `threading.current_thread().name` ends with `"-0"` and `make_dataset(240)` otherwise → `ValueError` matching `"dataset length mismatch"`; worker exit codes `[1, 1]`. Do not use a global counter: cloudpickle copies by-value module globals separately into each worker, so a counter would never increment.
- `test_global_batch_smaller_than_workers_fails`: N=3, `global_batch_size=2` → `ValueError` matching `"global_batch_size"`; exit codes all 1.
- `test_worker_disconnect_aborts`: one real thread worker, plus one fake worker (handshake + heartbeats + READY with `dataset_len 256`, then closes its connection once PLAN arrives) → `TrainingAborted` whose reason contains `"disconnected"`; the real worker's exit code is 1.

- [ ] **Step 2: Implement.** Verify (compile). **User test command:** `& $PY -m pytest -q tests/test_coordinator.py`

---

### Task 12: Trainer API and local simulation mode

**Files:**
- Create: `src/trainmesh/training/trainer.py`, `src/trainmesh/sim/local.py`
- Modify: `src/trainmesh/__init__.py` (export `Trainer`)
- Test: `tests/test_trainer.py` (unit), `tests/test_sim_integration.py` (`@pytest.mark.integration`)

**Interfaces:**
- Consumes: `Coordinator`, `JobSpec`, `TrainConfig`, `load_latest_checkpoint`, `run_worker`/`WorkerOptions`.
- Produces:
  - **`Trainer`:**
    - `__init__(model, dataset, loss_fn, optimizer, *, mode="sync", strategy="ring", epochs=1, global_batch_size=256, compression=None, checkpoint_every=50, seed=0, max_steps=None, device="cpu", run_dir="runs", heartbeat_interval=1.0, dead_after=5.0, step_timeout=60.0, ready_timeout=600.0)`
    - `fit(*, host="0.0.0.0", port=29500, token=None, min_workers=1, local_workers=None, resume=None, join_timeout=None) -> nn.Module`
  - **`sim/local.py`:**
    - `spawn_local_workers(n: int, host: str, port: int, token: str, *, threads_per_worker: int | None = None) -> list[multiprocessing.Process]`
    - `stop_workers(procs, timeout: float = 5.0) -> None`
    - module-level `_worker_main(host, port, token, threads) -> None`

**Rules:**
- **Constructor validation.**
  - `optimizer` that is an `torch.optim.Optimizer` instance → `TypeError` containing `"factory"`; a non-callable → `TypeError`.
  - Build a `TrainConfig` and call `validate()`.
- **`fit` checks, in order:**
  1. If `multiprocessing.parent_process() is not None` → `RuntimeError` containing `"if __name__ == '__main__':"`.
  2. Local mode (`local_workers`): host `"127.0.0.1"`, port 0, `token = token or secrets.token_hex(16)`, `min_workers = local_workers`.
  3. Cluster mode with no token → `ValueError` containing `"token"`.
- **Run directory.**
  - Resume: `resume` is a path; `run_dir = Path(resume)`; the checkpoint is `load_latest_checkpoint(run_dir / "checkpoints")`, and if it is None → `FileNotFoundError`.
  - Otherwise `Path(self.run_dir) / f"{%Y%m%d-%H%M%S}-{strategy}"`. If that exists, append `-1`, `-2`, … using `mkdir(parents=True, exist_ok=False)`.
- **Execution.**
  - `asyncio.run(Coordinator(...).run())`.
  - In local mode, `on_listening` spawns the workers, and `stop_workers` runs in `finally`.
  - Return the model.
- **Spawning.**
  - `spawn_local_workers` uses `multiprocessing.get_context("spawn")` with `daemon=True`.
  - `threads = threads_per_worker or max(1, os.cpu_count() // n)`.
- **`_worker_main`:** `torch.set_num_threads(threads)` → `sys.exit(run_worker(WorkerOptions(host, port, token, data_host="127.0.0.1", data_port=0)))`.
- **`stop_workers`:** `join(timeout)`, then `terminate()` any still alive and `join` again.

- [ ] **Step 1: Write tests**

`test_trainer.py` (unit):
- `test_optimizer_instance_rejected`.
- `test_cluster_mode_requires_token`: `fit(min_workers=1)` without a token → `ValueError` matching `"token"`. This must fail before any socket opens.
- `test_fit_in_child_process_raises`: monkeypatch `multiprocessing.parent_process` to return `object()` → `RuntimeError` matching `"__main__"`.
- `test_run_dirs_unique`: two consecutive runs of the run-dir helper in the same second give different paths. Factor the run-dir creation into `_make_run_dir(base, strategy)` and test that.
- `test_resume_without_checkpoint_raises`: `FileNotFoundError` for an empty `tmp_path`.

`test_sim_integration.py` (integration):
- `test_local_ring_two_workers`: `Trainer(TinyNet(0), make_dataset(256), CrossEntropyLoss(), lambda p: SGD(p, lr=0.1), global_batch_size=32, max_steps=8, run_dir=tmp_path).fit(local_workers=2)` → a model is returned; `run_end` is in `metrics.jsonl`; `multiprocessing.active_children() == []` afterwards.
- `test_local_ps_two_workers`: same with `strategy="ps"`.
- `test_local_two_matches_one`: allclose with `atol=1e-5`.
- `test_local_resume`: run with `max_steps=4` and `checkpoint_every=2`, then `fit(local_workers=1, resume=<run dir>)` with the Trainer's `max_steps=6` → the first new `step_summary` `global_step == 4`.

- [ ] **Step 2: Implement.** Verify (compile). **User test commands:** `& $PY -m pytest -q tests/test_trainer.py` and `& $PY -m pytest -q -m integration tests/test_sim_integration.py`

---

### Task 13: CLI (`trainmesh join`, `trainmesh version`)

**Files:**
- Create: `src/trainmesh/cli.py`, `src/trainmesh/__main__.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `run_worker`, `WorkerOptions`, `DEFAULT_CONTROL_PORT`, `DEFAULT_DATA_PORT`.
- Produces:
  - `main(argv: list[str] | None = None) -> int`
  - `parse_address(text: str) -> tuple[str, int]`
  - `__main__.py`: `raise SystemExit(main())`

**Commands:**
- **`trainmesh join ADDRESS [--token T] [--data-port 29501] [--data-host 0.0.0.0] [--device cpu] [--connect-timeout 30] [--persist]`**
  - The token comes from `--token`, falling back to the env var `TRAINMESH_TOKEN`. If both are missing: print `"error: token required (--token or TRAINMESH_TOKEN)"` to stderr and return 2.
  - Configure `logging.basicConfig(level=INFO, format="[trainmesh worker] %(message)s")`.
  - Without `--persist`: return `run_worker(opts)`.
  - With `--persist`: loop `run_worker`, sleeping 2 s between runs, until `KeyboardInterrupt` → return 0.
- **`trainmesh version`** prints `f"trainmesh {__version__} (torch {torch.__version__}, python {platform.python_version()})"` and returns 0.
- **`parse_address`:**
  - `"10.0.0.5:29500"` → `("10.0.0.5", 29500)`
  - `"10.0.0.5"` → `("10.0.0.5", 29500)`
  - `"host:abc"` or port 0 or port > 65535 → `ValueError`; argparse reports it as a usage error (exit 2).

- [ ] **Step 1: Write `tests/test_cli.py`**

- `parse_address` cases (above).
- `test_version_output` (capsys): starts with `"trainmesh 0.1.0"`.
- `test_join_requires_token`: env var unset (monkeypatch `delenv`) → `main(["join", "1.2.3.4"]) == 2`.
- `test_join_builds_options`: monkeypatch `trainmesh.cli.run_worker` to record its argument and return 0 → `main(["join", "1.2.3.4:4000", "--token", "t", "--data-port", "5000"]) == 0`; the recorded options have `host == "1.2.3.4"`, `port == 4000`, `token == "t"`, `data_port == 5000`.
- `test_join_token_from_env`: `TRAINMESH_TOKEN=abc` → recorded `token == "abc"`.
- `test_persist_loops_until_interrupt`: the fake `run_worker` returns 0, 0, then raises `KeyboardInterrupt`; `time.sleep` monkeypatched to a no-op → `main([... "--persist"]) == 0` and the fake was called 3 times.

- [ ] **Step 2: Implement.** Verify (compile, plus `& $PY -m trainmesh version` prints the version line; running this command is allowed, it is not a test). **User test command:** `& $PY -m pytest -q tests/test_cli.py`

---

### Task 14: Examples and benchmarks

**Files:**
- Create: `examples/mnist_sim.py`, `examples/mnist_cluster.py`, `examples/cifar_cluster.py`
- Create: `benchmarks/__init__.py`, `benchmarks/models.py`, `benchmarks/analysis.py`, `benchmarks/run_benchmark.py`, `benchmarks/plot_results.py`
- Test: `tests/test_benchmark_analysis.py`, `tests/test_plot_results.py`

**Interfaces:**
- Consumes: `Trainer`, `read_metrics`.
- Produces:
  - **`benchmarks/models.py`:**
    - `MnistMLP` (784 → 256 → 128 → 10)
    - `CifarCNN`: conv-heavy with a small parameter count. Conv 3→32, 32→64, 64→128 (3×3, padding 1, ReLU, MaxPool after the first two), global average pool, `Linear(128, 10)`.
    - `SyntheticMLP` + `synthetic_dataset(n=4096)`: no download, used for smoke runs.
    - Dataset factories `mnist_train()`, `mnist_test()`, `cifar_train()`, `cifar_test()` (torchvision, root `"./data"`, `download=True`, ToTensor + standard normalization).
    - `evaluate(model, dataset, batch_size=1000) -> float` (accuracy 0..1).
  - **`benchmarks/analysis.py`:**
    - `summarize_run(events: list[dict], warmup: int) -> dict` with keys `step_ms_median`, `compute_ms_median`, `comm_ms_median`, `comm_fraction`, `samples_per_s`, `final_loss`
    - `speedup(t1: float, tn: float) -> float`
    - `efficiency(s: float, n: int) -> float`
    - `karp_flatt(s: float, n: int) -> float | None` (`n == 1` → None)
  - **`benchmarks/plot_results.py`:**
    - `plot_all(results: dict, out_dir: Path) -> list[Path]` writes `speedup.png`, `efficiency.png`, `compute_comm.png` and `ps_vs_ring.png` (300 dpi, Agg backend).
    - `karp_flatt_table(results) -> list[dict]`
    - CLI: `python -m benchmarks.plot_results RESULTS.json --out report/figures`
  - **`benchmarks/run_benchmark.py`:** CLI with `--model {synthetic,mlp,cnn} --workers 1 2 3 4 --strategies ring ps --steps 220 --warmup 20 --repeats 3 --global-batch 256 --out PATH`.
    - Mode: `--local` (sim mode), or `--host/--port/--token` (cluster mode, where workers run `trainmesh join --persist`).
    - `--eval` evaluates accuracy on the test set.
    - Writes results JSON `{"meta": {...}, "runs": [{"strategy", "workers", "repeat", **summary, "accuracy", "run_dir"}]}`.

**`summarize_run` definitions:**
- Use the `step` events with `global_step >= start_step + warmup`.
- Per `global_step`, take the max over workers of `step_ms`, `compute_ms` and `comm_ms`; then the medians over steps.
- `comm_fraction = comm_med / (compute_med + comm_med)`.
- `samples_per_s = global_batch / (step_ms_median / 1000)`, with `global_batch` from the `run_start` event.
- `final_loss` = the last `step_summary` loss.

**Examples:**
- Each pre-downloads its dataset in `main()` before `fit` (avoids concurrent-download races).
- Each defines its model in the script (pickled by value).
- Each uses argparse and an `if __name__ == "__main__":` guard, and prints the final test accuracy.
- `mnist_sim.py`: `--workers 4 --strategy ring --epochs 1`.
- `mnist_cluster.py` and `cifar_cluster.py`: `--host 0.0.0.0 --port 29500 --token (required) --workers 2 --strategy ring --epochs 1`.

- [ ] **Step 1: Write tests**

`test_benchmark_analysis.py`:
- **Synthetic events:**
  - `run_start` with `global_batch=256`, `start_step=0`.
  - 2 workers × steps 0..9 with `step_ms` 100/120, `compute_ms` 80/90, `comm_ms` 20/30.
  - `step_summary` events with `loss = 1.0 - 0.05 * g`.
- With `warmup=2`: `step_ms_median == 120`, `compute_ms_median == 90`, `comm_ms_median == 30`, `comm_fraction == 0.25`, `samples_per_s == pytest.approx(256 / 0.12)`, `final_loss == pytest.approx(0.55)`.
- `speedup(10, 4) == 2.5`; `efficiency(2.5, 4) == 0.625`; `karp_flatt(2.5, 4) == pytest.approx(0.2)`; `karp_flatt(1.0, 1) is None`.

`test_plot_results.py`:
- Synthetic results for ring/ps × workers 1..4 → `plot_all(results, tmp_path)` returns 4 existing non-empty PNGs.
- `karp_flatt_table` has a row for each (strategy, workers > 1).

- [ ] **Step 2: Implement.** Verify (compile, including `benchmarks` and `examples`).

- [ ] **Step 3: User commands** (do not run):
  - `& $PY -m pytest -q tests/test_benchmark_analysis.py tests/test_plot_results.py`
  - Smoke run: `& $PY -m benchmarks.run_benchmark --model synthetic --local --workers 1 2 --strategies ring ps --steps 30 --warmup 5 --repeats 1 --out benchmarks/results/smoke.json`

---

### Task 15: README, LICENSE, packaging

**Files:**
- Create: `README.md`, `LICENSE`
- Modify: none (pyproject already complete)

**README sections:**
1. What TrainMesh is (2 sentences).
2. Install:
   - from source: `pip install -e ".[bench]"`;
   - CPU torch hint: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
3. Quickstart on one machine (`examples/mnist_sim.py`).
4. Real cluster:
   - same Python minor version and same torch version everywhere;
   - wired LAN;
   - the firewall rule exactly as in spec §17: `New-NetFirewallRule -DisplayName "TrainMesh" -Direction Inbound -Protocol TCP -LocalPort 29500-29501 -Action Allow -Profile Private,Domain`;
   - start the coordinator script;
   - `trainmesh join <ip>:29500 --token <token>` on each worker.
5. API: a Trainer arguments table, and `fit()` arguments.
6. How it works: the two planes, fixed global batch + `b_i/G` scaling, ring vs PS, checkpoints. Link to `masterplan.md`.
7. Benchmarks: the run and plot commands.
8. Running tests:
   - unit: `python -m pytest -q -m "not integration"`;
   - integration: `python -m pytest -q -m integration`.
9. Limitations and roadmap:
   - Must tier only: no automatic fault recovery (a failed worker aborts the run; resume from the checkpoint), no load balancing, no async, no compression, no dashboard. Each maps to its Should/Could ID.
   - The coordinator is a single point of failure.
   - Trusted LAN only. JOB_SPEC is unpickled code, protected only by the token.
   - CPU first.
10. License.

**LICENSE:** MIT, `Copyright (c) 2026 TrainMesh contributors`.

- [ ] **Step 1: Write README.md and LICENSE.**
- [ ] **Step 2: Build check** (allowed; not a test):

```powershell
& $PY -m build
& $PY -m twine check dist/*
```

Expected: `dist/trainmesh-0.1.0.tar.gz` and `dist/trainmesh-0.1.0-py3-none-any.whl` are created, and twine reports `PASSED` for both.

- [ ] **Step 3: User commands** (never run by agents; publishing is the user's decision):
  - `& $PY -m twine upload --repository testpypi dist/*`
  - then `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple trainmesh` on a clean machine.

---

# Phase 2: Should-lite (scope set 2026-12-05)

**Scope ruling:** the user delegated the decision. Build S2 (load balancing), S5 (async parameter server) and S1-lite (auto-restart from checkpoint). S3 (dashboard), S4 (fp16), S6 (network emulation) and C1–C3 are dropped and appear in the README roadmap as future work.

**Order:** strictly sequential, Task 16 → 17 → 18, because the tasks share config.py, planner.py, loop.py, server.py, trainer.py, run_benchmark.py and README.md. All Global Constraints above still apply: no pytest by agents, no git writes, compile checks only, tests bind 127.0.0.1.

### Task 16: Load balancing (S2) + straggler simulation

**Files:**
- Modify: `config.py`, `coordinator/planner.py`, `coordinator/server.py`, `worker/agent.py`, `worker/loop.py`, `training/trainer.py`, `sim/local.py`, `cli.py`, `benchmarks/run_benchmark.py`, `README.md`
- Create: `worker/profile.py`
- Tests: `tests/test_planner.py`, `tests/test_profile.py`, `tests/test_coordinator.py`, `tests/test_cli.py`

**Interfaces:**
- **`TrainConfig`:** add `load_balance: bool = True` and `profile_steps: int = 10` (validate: `profile_steps >= 1`).
- **`worker/profile.py`:** `profile_throughput(model, loss_fn, dataset, device, *, batch_size: int = 32, steps: int = 10, slowdown: float = 0.0) -> float` (samples/s).
  - Runs on a `copy.deepcopy(model)`: forward + backward, no optimizer step.
  - `batch_size = min(32, len(dataset))`; indices are `range(batch_size)`.
  - After each step it sleeps `slowdown * step_compute_seconds`.
  - Returns `> 0`.
- **`StepContext`:** add `slowdown: float = 0.0`. In `run_steps`, after the backward pass, `time.sleep(slowdown * compute_seconds)`; this sleep is counted inside `compute_ms`.
- **`WorkerOptions`:** add `slowdown: float = 0.0`.
  - CLI: `trainmesh join ... --slowdown F` (float ≥ 0; testing only).
  - `run_worker`: after `build_dataset`, run the profile when `job.config.load_balance`, otherwise send `throughput=None`. Send `READY {"dataset_len", "throughput"}` and pass the slowdown to `StepContext`.
- **`make_plan`:** add a `weights: Sequence[float] | None = None` kwarg → `split_batch(G, weights or [1.0] * N)`. Weights are in rank order (sorted by worker_id), and `len(weights)` must equal N (else `ValueError`).
- **Coordinator:**
  - Collects `throughput` from the READY headers.
  - If `config.load_balance` and every throughput is a float `> 0`, it builds `weights = [tp of each rank in worker_ids order]`; otherwise `None` (equal split).
  - `run_start` gains `batch_sizes`, and a `load_balance` event is logged `{worker_id, throughput, batch_size}` per worker.
- **Sim mode:**
  - `spawn_local_workers(..., slowdowns: Sequence[float] | None = None)`; `_worker_main` takes the slowdown.
  - `Trainer(..., load_balance=True)`; `fit(..., local_slowdowns: Sequence[float] | None = None)`, whose length must equal `local_workers`.
- **Benchmark:** add `--straggler FACTOR` (sim mode: worker 0 gets that slowdown) and `--no-load-balance`. Each result row records `load_balance` and `straggler`.

**Tests:**
- planner:
  - `weights=[3, 1]` with `G=32` → `batch_sizes == [24, 8]`;
  - wrong weights length → `ValueError`.
- profile:
  - the result is `> 0`;
  - `slowdown=1.0` gives a lower throughput than `0.0` (same model and data, 5 steps each), asserted as `tp_slow < tp_fast`.
- coordinator (thread workers):
  - **straggler split:** 2 workers, worker 0 with `slowdown=2.0` via `start_thread_workers(..., slowdown=...)` per worker. `start_thread_workers` gets a `per_worker_opts: list[dict] | None` parameter. Result: in `run_start.batch_sizes`, the slow worker's entry is smaller than the fast one's.
  - **math unchanged:** the final params still match an N=1 run (`allclose atol=1e-5`).
  - **`load_balance=False`:** equal split.
- cli: `--slowdown 0.5` reaches `WorkerOptions.slowdown`.
- **User command:** `& $PY -m pytest -q tests/test_planner.py tests/test_profile.py tests/test_coordinator.py tests/test_cli.py`

### Task 17: Async parameter server (S5)

**Files:**
- Modify: `config.py`, `coordinator/planner.py`, `coordinator/server.py`, `worker/loop.py`, `worker/comm.py`, `benchmarks/run_benchmark.py`, `README.md`
- Tests: `tests/test_config.py`, `tests/test_coordinator.py`, `tests/test_planner.py`, `tests/test_async.py` (new)

**Semantics** (spec §8.3):
- Workers run independently, with no barrier between them.
- Each worker step `g` takes its slice as in sync mode, computes the gradient as the local mean (**NO** `b_i/G` scaling), and pushes it.
- The coordinator applies each push immediately as one optimizer step, serialized by an `asyncio.Lock` and run in the executor. It then replies with fresh params to that worker only.
- **Staleness:**
  - `staleness = server_version - worker_version`.
  - If `staleness > max_staleness`, the gradient is dropped (not applied) and the reply carries the current params with `applied=False`.
  - `server_version` increments on every applied push.

**Interfaces:**
- **`TrainConfig`:**
  - add `max_staleness: int = 4` (validate `>= 0`);
  - `validate()` now accepts `mode="async"` with `strategy="ps"`; async with ring still raises `ValueError`.
  - Update the `test_config` case that expected `NotImplementedError("S5")`: async+ps is now valid.
- **Plan:** add a `mode` field, and add the `"mode"` key to `for_rank` (update the planner test's exact key set).
- **Pure helper** in `server.py`: `accept_push(server_version: int, worker_version: int, max_staleness: int) -> bool`.
- **Worker:**
  - `run_steps`: when `plan["mode"] == "async"`, the flat gradient is unscaled; otherwise unchanged.
  - `NetComm`:
    - tracks `self.version` (starts from the init PARAMS header `version`, default 0);
    - sends `GRAD_PUSH {"gen", "step", "version"}`;
    - reads `version`, `applied` and `staleness` from the reply (`kind` stays `"step"`, `step == g`);
    - includes the last `staleness` in its METRICS.
- **Coordinator async loop:**
  - One task per worker, each looping until that worker has pushed `total_steps - start_step` gradients: `wait_or_fail(grad_q.get(), step_timeout)` → validate → apply or drop → send PARAMS.
  - Rank 0's task also handles checkpoints, with the same `checkpoint_due` (incl. `steps_per_epoch`) as sync PS: after replying to rank 0's step `g`, it waits for rank 0's CKPT_STATE and saves a checkpoint at `global_step = g + 1`.
  - Resume in async mode starts all workers from that step (documented approximation).
  - The init PARAMS header carries `version`.
  - A `run_end` event adds `pushes_applied` and `pushes_dropped`.
- **Benchmark:** a `--strategies` value `ps-async` maps to `strategy="ps", mode="async"`.

**Tests:**
- `accept_push` table: `(5, 5, 4)` True; `(9, 5, 4)` True; `(10, 5, 4)` False.
- **async trains:** 2 thread workers, 30 steps, `TinyNet`/`make_dataset`.
  - Exit codes `[0, 0]`.
  - The average of the last 5 `step_summary` losses is below the first 5.
  - The `step` events include `staleness`.
  - `pushes_applied > 0`.
- **staleness drop:** a stub coordinator-side unit test, or a coordinator run with `max_staleness=0` and 2 workers. Assert `pushes_dropped + pushes_applied == expected total pushes`, and training completes.
- **async + ring:** raises `ValueError`.
- **User command:** `& $PY -m pytest -q tests/test_config.py tests/test_planner.py tests/test_async.py tests/test_coordinator.py`

### Task 18: Auto-restart from checkpoint (S1-lite) + README roadmap

**Files:**
- Modify: `errors.py`, `training/trainer.py`, `README.md`
- Tests: `tests/test_trainer.py`, `tests/test_sim_integration.py`

**Interfaces:**
- **`errors.py`:** add `class WorkerLost(TrainingAborted)`. The local-mode watcher in `trainer.py` raises `WorkerLost` (same message, containing "exited with code") instead of `RuntimeError`. Update any test that expected `RuntimeError` from the watcher.
- **`fit(..., max_restarts: int = 0)`** (validate `>= 0`). On `TrainingAborted` (incl. `WorkerLost`):
  1. If `restarts < max_restarts`, log WARNING `"worker failure: <reason>; restarting from step <s> with <n> worker(s)"`.
  2. Append a `restart` event to the same run's `metrics.jsonl` `{restart, from_step, workers, reason}`, using `MetricsLogger` in append mode.
  3. Resume from `load_latest_checkpoint(run_dir/"checkpoints")` (or from scratch with the same run dir if none exists).
  4. Retry with:
     - **local mode:** `local_workers = max(1, current - 1)`; `local_slowdowns` is trimmed to match;
     - **cluster mode:** `min_workers = max(1, current - 1)` and `join_timeout = join_timeout or 60.0`. Survivors rejoin via `trainmesh join --persist`.
  5. Otherwise re-raise.
- The same run directory is reused across restarts, so its metrics and checkpoints continue.
- **README:**
  - a "Fault tolerance demo" section: sim mode `fit(local_workers=3, max_restarts=2)`, kill one worker process, training continues with 2 workers; cluster mode uses `--persist`;
  - the roadmap marks S3, S4, S6 and C1–C3 as future work;
  - S1 full in-place recovery is listed as future, and S1-lite as done.

**Tests:**
- unit: `max_restarts=-1` → `ValueError`.
- **integration** (sim; marked):
  - Dataset: `KillOnceDataset(base, flag_path, kill_after=40)`, defined at module level in `tests/helpers.py`.
    - `__getitem__` counts calls; at count == `kill_after`, if `os.remove(flag_path)` succeeds (only one process wins), it calls `os._exit(7)`.
    - If the flag is already gone, it serves normally.
  - Run: `local_workers=3, max_restarts=1, max_steps=12, checkpoint_every=2, global_batch_size=24`, with `join_timeout=60` on fit.
  - Assert:
    - `fit` returns;
    - `metrics.jsonl` has exactly one `restart` event;
    - the last `step_summary` `global_step == 11`;
    - the final params match a straight 1-worker run of 12 steps (`allclose atol=1e-5`), since the fixed `G` makes restarting with fewer workers equivalent.
- **User command:** `& $PY -m pytest -q tests/test_trainer.py` and `& $PY -m pytest -q -m integration tests/test_sim_integration.py`

---

# Phase 3: Emulated cluster for one-machine benchmarks (user chose option A, 2026-12-06)

**Why:** the user has no lab cluster yet and wants benchmarks on one machine (Ryzen 7 PRO 6850U, 8 physical cores, 15 GB RAM). Plain sim mode gives misleading speedup for two reasons:
1. `cores // N` threads per worker makes the 1-worker baseline unfair.
2. Loopback makes communication nearly free, which hides the parameter-server bottleneck (N·L at the server vs about 2L in a ring).

Option A fixes both with a fixed thread count per worker and per-node bandwidth emulation (S6-lite revived for benchmarking).

### Task 19: Fixed threads per worker + per-node bandwidth emulation

**Files:**
- Modify: `src/trainmesh/protocol/transport.py`, `src/trainmesh/training/trainer.py`, `benchmarks/run_benchmark.py`, `README.md`
- Create: `src/trainmesh/protocol/netem.py`
- Test: `tests/test_netem.py` (new), `tests/test_trainer.py`

**Interfaces:**
- **`fit(..., local_threads: int | None = None)`.** In local mode it is passed through as `spawn_local_workers(..., threads_per_worker=local_threads)`. `None` keeps today's `cores // N`. It must be an int ≥ 1 when given, and passing it without `local_workers` is a `ValueError`.
- **`protocol/netem.py`** (per-process network emulation, configured by environment variables so that spawned workers inherit it):
  - `TRAINMESH_NET_MBPS` (float > 0): egress bandwidth of this node in megabits per second. Unset or empty means no emulation.
  - `TRAINMESH_NET_LATENCY_MS` (float ≥ 0, default 0): one-way latency added to every frame.
  - `settings() -> tuple[float | None, float]` reads the environment at call time and returns `(bytes_per_second | None, latency_seconds)`. Invalid values raise `ValueError` with a clear message.
  - `async throttle(nbytes: int) -> None`. If bandwidth is set:
    1. acquire the **node egress lock** (one `asyncio.Lock` per running event loop, kept in a `weakref.WeakKeyDictionary` keyed by the loop, so that a lock is never reused across loops);
    2. `await asyncio.sleep(nbytes / bytes_per_second)`;
    3. release the lock;
    4. then `await asyncio.sleep(latency)` **outside** the lock, because propagation delay overlaps with other sends.

    If only a latency is set, it sleeps the latency. If nothing is set, it returns immediately with no awaits beyond the env check.
  - The model is egress only: each process is one node with one NIC. All of its connections (control plane + ring) share that NIC, so a parameter server sending N·L is serialized, while each ring node sends about 2L. Document this simplification: ingress is not modelled.
- **`Connection.send`:** after building the frame and before writing it, `await netem.throttle(prefix_len + payload_nbytes)`. This applies to every frame type. The existing per-connection send lock stays in place, and the throttle happens while that lock is held, so frame order is unchanged.
- **Benchmark** (`run_benchmark.py`):
  - `--threads-per-worker INT` (local mode; passes `local_threads`; recommended 2 on this machine);
  - `--net-mbps FLOAT` and `--net-latency-ms FLOAT`, which set `os.environ` before each `fit` and restore it after;
  - every result row and `meta` record `threads_per_worker`, `net_mbps` and `net_latency_ms`.
- **README:** an "Emulated cluster (one machine)" section:
  - why the fixed threads and emulated bandwidth are needed;
  - example commands: `--threads-per-worker 2 --net-mbps 1000 --net-latency-ms 0.2` and `--net-mbps 100`;
  - the honesty note "results are an emulation; real-LAN numbers may differ";
  - a warning to keep `dead_after` and `step_timeout` larger than the largest frame transmit time;
  - the roadmap row S6 becomes "S6-lite done (egress bandwidth + latency via env vars)".

**Tests** (`tests/test_netem.py`; use `monkeypatch.setenv`/`delenv`; async tests via `asyncio.run`):
- No env set: `throttle(10_000_000)` returns in under 0.05 s.
- `TRAINMESH_NET_MBPS=8` (1 MB/s): `throttle(200_000)` takes at least 0.18 s.
- Two concurrent throttles of 100_000 bytes each with `asyncio.gather` take at least 0.18 s in total. This shows they are serialized on the node lock.
- Latency only (`TRAINMESH_NET_LATENCY_MS=100`): `throttle(10)` takes at least 0.09 s. Two concurrent calls take less than 0.18 s, because latency is not serialized.
- Invalid `TRAINMESH_NET_MBPS=abc` → `ValueError`.
- Two different event loops (two sequential `asyncio.run` calls) both work, so no lock is reused across loops.
- End to end: with `TRAINMESH_NET_MBPS=8`, a 200_000-byte payload sent over `connection_pair` takes at least 0.18 s to arrive.
- trainer: `fit(local_threads=0)` → `ValueError`; `fit(local_threads=2)` without `local_workers` → `ValueError`. Both must fail before any run dir is created.

**User commands:**
- `& $PY -m pytest -q tests/test_netem.py tests/test_trainer.py tests/test_transport.py`
- smoke: `& $PY -m benchmarks.run_benchmark --model synthetic --local --workers 1 2 4 --strategies ring ps --steps 40 --warmup 5 --repeats 1 --threads-per-worker 2 --net-mbps 100 --out benchmarks/results/emu-smoke.json`

### Task 20: Benchmark extras for figures F9/F10 and the accuracy run

**Why:** the first benchmark runs (6 Dec) produced F5–F8, but three things are missing:
- **F10 straggler chart:** there is no plot for it.
- **F9 restart loss curve:** there is no reproducible kill-and-restart script.
- **Accuracy:** `run_benchmark` is capped at 1 epoch with plain SGD (lr 0.05, no momentum), so it cannot show the model actually learns.

**Files:**
- Modify: `benchmarks/run_benchmark.py`, `benchmarks/plot_results.py`, `README.md` (Benchmarks section only)
- Create: `benchmarks/fault_demo.py`
- Tests: `tests/test_plot_results.py`, `tests/test_run_benchmark_dirs.py` (or a new `tests/test_bench_cli.py`)

**Interfaces:**
- **`run_benchmark.py` flags:**
  - `--epochs INT` (default 1), `--lr FLOAT` (default 0.05) and `--momentum FLOAT` (default 0.0). All three are passed to `Trainer`/SGD and recorded in `meta`.
  - Validation: `epochs >= 1`, `lr > 0`, `0 <= momentum < 1`, all finite.
- **`benchmarks/fault_demo.py`.** A runnable script with a `__main__` guard. It is the reproducible fault-tolerance demo.
  - CLI: `--model {synthetic,mlp,cnn}` (default `mlp`), `--workers` (default 3), `--steps` (default 60), `--kill-after-reads` (default 400), `--threads-per-worker` (default 2), `--net-mbps` (default 1000), `--out-dir` (default `runs/fault-demo`).
  - It wraps the train dataset in a module-level `KillOnce(torch.utils.data.Dataset)`. That class creates a flag file and `os._exit(7)`s the first worker that reaches N reads, using the same pattern as `tests/helpers.KillOnceDataset`.
  - Training: `Trainer(..., checkpoint_every=10, epochs=enough, max_steps=steps, load_balance=False)` and `fit(local_workers=workers, max_restarts=1, local_threads=..., join_timeout=60)`.
  - It sets/restores the net env like `run_benchmark` does, and prints the run dir and the `restart` event.
- **`plot_results.py`:**
  - `plot_straggler(lb_results: dict, nolb_results: dict, out_dir) -> Path` writes `straggler.png`: a bar chart of `step_ms_median` with vs without load balancing, annotated with the ratio.
  - `plot_loss_with_restart(metrics_path, out_dir) -> Path` writes `loss_restart.png`: the `step_summary` loss vs `global_step`, with a vertical line at each `restart` event's `from_step`, labelled "restart (N workers)". If a step appears twice after a restart, plot both attempts in different colours.
  - CLI stays backward compatible (`python -m benchmarks.plot_results RESULTS.json --out DIR` unchanged) and adds:
    - `--straggler LB.json NOLB.json --out DIR`
    - `--loss-restart METRICS.jsonl --out DIR`
- **README Benchmarks section:** add the accuracy-run command, the `fault_demo.py` command and the two new plot commands.

**Tests:**
- `plot_straggler` on synthetic dicts writes a non-empty PNG.
- `plot_loss_with_restart` on a tmp `metrics.jsonl` (two attempts, one `restart` event) writes a non-empty PNG.
- The flag-validation helper rejects `epochs=0`, `lr=0`, `momentum=1.0` and `nan`.
- Do not run `fault_demo` in tests (it would kill processes and take time); a compile check only.

**User commands:**
- `& $PY -m pytest -q tests/test_plot_results.py tests/test_run_benchmark_dirs.py`
- accuracy: `& $PY -m benchmarks.run_benchmark --model cnn --local --workers 4 --strategies ring --threads-per-worker 2 --net-mbps 1000 --epochs 5 --steps 975 --warmup 10 --repeats 1 --lr 0.05 --momentum 0.9 --eval --out benchmarks/results/cnn-acc.json`
- fault demo: `& $PY -m benchmarks.fault_demo --model mlp --workers 3`
- plots:
  - `& $PY -m benchmarks.plot_results --straggler benchmarks/results/straggler-lb.json benchmarks/results/straggler-nolb.json --out report/figures/straggler`
  - `& $PY -m benchmarks.plot_results --loss-restart runs/fault-demo/<run>/metrics.jsonl --out report/figures/fault`
