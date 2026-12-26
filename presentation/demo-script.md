# TrainMesh live demo script (about 5 minutes)

Run everything from the repo root with the dev venv active (`C:\Users\I-TECH\.venvs\trainmesh`). Sim mode needs no network.

## Step 1: simulation mode (about 2 min)

```powershell
python examples/mnist_sim.py --workers 4 --strategy ring --epochs 1
```

- 4 worker processes start on this machine; point at the console: the loss falls step by step.
- Optional second run to show the other strategy: `--strategy ps`.
- MNIST must already be downloaded (see checklist), otherwise the first run spends the demo time downloading.

## Step 2: kill a worker, watch the auto-restart (about 2 min)

```powershell
python -m benchmarks.fault_demo
```

- Defaults: MLP model, 3 workers, 60 steps, one worker process is killed after 400 dataset reads, checkpoint every 2 steps. Output goes to `runs/fault-demo`.
- Point out: heartbeat/abort message, a `restart` event, training resumes from the last checkpoint with 2 workers, run finishes 60/60.
- Optional: plot the loss curve afterwards (as in `benchmarks/fault_demo.py` docstring):
  `python -m benchmarks.plot_results --loss-restart <run>/metrics.jsonl --out report/figures/fault`
  (this overwrites the figure used in the slides; use a different `--out` if you do not want that).

## Step 3: results (about 1 min)

- Show that the loss keeps falling across the restart and the run ends at step 60/60.
- Return to slide 12/13 for the benchmark numbers (emulated cluster on one 8-core machine).

## Backup video

- Record a screen capture of steps 1 and 2 (full run, with audio-free console visible) and keep it on the presenting laptop and on a USB stick.
- Open it in the player before the talk starts so it is one click away from slide 11.
- Switch to it immediately if the console hangs, a download starts, or the machine is slow. A real-cluster run (masterplan section 17) has not been done, so the video should be of sim mode.

## Day-before checklist (masterplan section 16)

- Pre-download the datasets (MNIST for the demo; CIFAR if you will show benchmarks): run `python examples/mnist_sim.py --workers 2 --epochs 1` once.
- If a real cluster is shown: apply the firewall rule (admin PowerShell) and note the coordinator IP.
  `New-NetFirewallRule -DisplayName "TrainMesh" -Direction Inbound -Protocol TCP -LocalPort 29500-29501 -Action Allow -Profile Private,Domain`
- Check `trainmesh version` matches on every machine used.
- Record or re-check the backup video.
- Charge the laptop, bring the charger, plan for projector resolution.
- 30 minutes before: one full dry run of steps 1 and 2 with the slides open.
