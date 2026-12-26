"""Draw the architecture and process diagrams (F1-F7) for the TrainMesh report.

Run with the venv python:  C:\\Users\\I-TECH\\.venvs\\trainmesh\\Scripts\\python.exe report/make_diagrams.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = Path(__file__).parent / "figures" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, LBLUE = "#1F4E79", "#DCE9F5"
GREEN, LGREEN = "#2E7D32", "#E3F1E4"
ORANGE, LORANGE = "#C55A11", "#FBE5D6"
GREY = "#555555"


def box(ax, x, y, w, h, text, fc=LBLUE, ec=BLUE, fs=10, bold=False, lw=1.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")


def arrow(ax, p, q, color=GREY, style="-|>", lw=1.6, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14, color=color,
                                 lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}"))


# ---------------------------------------------------------------- F1
def f1():
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.0, 5.8)
    ax.axis("off")
    ax.add_patch(Rectangle((0.3, 3.1), 9.4, 2.6, fc="#F6F9FC", ec=BLUE, lw=1.8))
    ax.text(0.5, 5.45, "Coordinator (main machine, one asyncio event loop)", fontsize=11,
            fontweight="bold", color=BLUE, va="center")
    names = [("Trainer.fit", 0, 1), ("Planner\n(b_i, offsets, ring)", 1, 1), ("Metrics\n(JSONL)", 2, 1),
             ("Parameter server\n(sync / async)", 0, 0), ("Registry +\nheartbeats", 1, 0), ("Checkpoints", 2, 0)]
    for n, c, r in names:
        box(ax, 0.6 + c * 3.0, 3.45 + r * 0.95 if r == 0 else 4.4, 2.6, 0.75, n, fs=9.5)
    wx = [0.9, 4.0, 7.1]
    for i, x in enumerate(wx):
        box(ax, x, 0.8, 2.0, 1.2, f"Worker {i}\nmodel replica\nlocal data", fc=LGREEN, ec=GREEN, fs=10)
        arrow(ax, (x + 1.0, 2.0), (x + 1.0, 3.1), color=BLUE, style="<|-|>")
    ax.text(5.0, 2.55, "control plane (TCP 29500)", ha="center", va="center", fontsize=10,
            color=BLUE, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.5))
    for a_, b_ in [(0, 1), (1, 2)]:
        arrow(ax, (wx[a_] + 2.0, 1.4), (wx[b_], 1.4), color=ORANGE, lw=2.2)
    ax.add_patch(FancyArrowPatch((wx[2] + 1.0, 0.8), (wx[0] + 1.0, 0.8), arrowstyle="-|>",
                                 mutation_scale=14, color=ORANGE, lw=2.2,
                                 connectionstyle="arc3,rad=-0.3"))
    ax.text(5.0, -0.75, "data plane: ring (TCP 29501)   W0 → W1 → W2 → W0", ha="center",
            fontsize=10, color=ORANGE, fontweight="bold")
    fig.savefig(OUT / "architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- F2
def f2():
    n = 3
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    cols = ["Rank 0", "Rank 1", "Rank 2"]
    x0, cw, rh = 2.4, 2.45, 0.55
    for j, c in enumerate(cols):
        ax.text(x0 + j * cw + cw / 2, 5.05, c, ha="center", fontsize=11, fontweight="bold")
    ax.text(0.1, 5.05, "Phase / step", fontsize=11, fontweight="bold")
    row = 0
    y = 4.45
    for phase, label, fc, ec in [("rs", "Reduce-scatter", LBLUE, BLUE), ("ag", "All-gather", LORANGE, ORANGE)]:
        ax.text(0.1, y + 0.2, label, fontsize=10.5, fontweight="bold", color=ec)
        y -= 0.4
        for s in range(n - 1):
            ax.text(0.35, y - 0.05, f"step s = {s}", fontsize=10, va="center")
            for r in range(n):
                if phase == "rs":
                    si, ri = (r - s) % n, (r - s - 1) % n
                else:
                    si, ri = (r + 1 - s) % n, (r - s) % n
                verb = "add" if phase == "rs" else "copy"
                box(ax, x0 + r * cw + 0.08, y - 0.32, cw - 0.16, 0.7,
                    f"send chunk {si}  \u2192 rank {(r + 1) % n}\nrecv chunk {ri}  ({verb})",
                    fc=fc, ec=ec, fs=9)
            y -= 0.95
        y -= 0.1
    ax.text(5.0, 0.05,
            "Reduce-scatter: send (r\u2212s) mod N, receive and add (r\u2212s\u22121) mod N.   "
            "All-gather: send (r+1\u2212s) mod N, receive and copy (r\u2212s) mod N.",
            ha="center", fontsize=8.8, color=GREY)
    fig.savefig(OUT / "ring_allreduce.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- F3
def f3():
    import numpy as np
    ns = np.arange(1, 9)
    ps = ns * 1.0
    ring = 2 * (ns - 1) / ns
    fig, ax = plt.subplots(figsize=(8, 4.6))
    w = 0.38
    ax.bar(ns - w / 2, ps, w, label="Parameter server: N\u00b7L", color=ORANGE)
    ax.bar(ns + w / 2, ring, w, label="Ring node: 2(N\u22121)/N\u00b7L", color=BLUE)
    ax.set_xlabel("Number of workers N")
    ax.set_ylabel("Bytes per step through one node (units of L)")
    ax.set_xticks(ns)
    ax.set_title("Per-node traffic per step (L = gradient size, normalised to 1)")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(OUT / "ps_vs_ring_traffic.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- F4
def f4():
    fig, ax = plt.subplots(figsize=(10, 7.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    lanes = {"Worker 2": 1.3, "Surviving workers": 3.6, "Coordinator": 6.0, "fit() / disk": 8.4}
    for name, x in lanes.items():
        box(ax, x - 0.9, 6.6, 1.8, 0.45, name, fc=LBLUE, ec=BLUE, fs=9.5, bold=True)
        ax.plot([x, x], [0.2, 6.6], color="#999999", lw=1, ls="--")
    ev = [
        ("note", "Worker 2 fails (process killed)", "Worker 2", 6.1, "#B00020"),
        ("note", "Detect: heartbeat timeout or socket EOF", "Coordinator", 5.6, BLUE),
        ("arrow", "COMM_FAILURE (ring neighbour)", "Surviving workers", "Coordinator", 5.15, BLUE),
        ("arrow", "ABORT", "Coordinator", "Surviving workers", 4.65, BLUE),
        ("arrow", "TrainingAborted + latest checkpoint (step 4)", "Coordinator", "fit() / disk", 4.15, BLUE),
        ("arrow", "restart with N−1 workers ('restart' event)", "fit() / disk", "Coordinator", 3.65, GREEN),
        ("arrow", "workers rejoin + re-authenticate", "Surviving workers", "Coordinator", 3.15, GREEN),
        ("arrow", "PLAN + weights from checkpoint: resume at step 4", "Coordinator", "Surviving workers", 2.65, GREEN),
        ("arrow", "training continues to the last step", "Surviving workers", "Coordinator", 2.15, BLUE),
        ("arrow", "DONE", "Coordinator", "Surviving workers", 1.65, BLUE),
        ("arrow", "fit() returns the trained model", "Coordinator", "fit() / disk", 1.15, BLUE),
    ]
    for e in ev:
        if e[0] == "note":
            _, text, lane, y, col = e
            x = lanes[lane]
            if col == "#B00020":
                ax.text(x, y, "✖", color=col, fontsize=15, ha="center", va="center")
                ax.text(x + 0.3, y, text, fontsize=9, va="center", color=col)
            else:
                ax.text(x, y, text, fontsize=8.8, va="center", ha="center", color=col,
                        bbox=dict(fc="#F6F9FC", ec=col, boxstyle="round,pad=0.25"))
            continue
        _, text, a_, b_, y, col = e
        xa, xb = lanes[a_], lanes[b_]
        arrow(ax, (xa, y), (xb, y), color=col)
        ax.text((xa + xb) / 2, y + 0.1, text, fontsize=8.6, ha="center", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.8))
    fig.savefig(OUT / "restart_sequence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- F5
def f5():
    """Message sequence of one job (ring mode, with the PS variant noted)."""
    fig, ax = plt.subplots(figsize=(8, 9.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12.4)
    ax.axis("off")
    w, c, nb = 1.5, 6.0, 9.1
    for x, name, fc, ec in [(w, "Worker r", LGREEN, GREEN), (c, "Coordinator", LBLUE, BLUE),
                            (nb, "Worker r+1", LGREEN, GREEN)]:
        box(ax, x - 0.85, 11.75, 1.7, 0.45, name, fc=fc, ec=ec, fs=11, bold=True)
        ax.plot([x, x], [0.25, 11.75], color="#999999", lw=1, ls="--", zorder=0)

    def msg(a_, b_, y, text, col=BLUE, ls="-", style="-|>"):
        arrow(ax, (a_, y), (b_, y), color=col, ls=ls, style=style, lw=1.4)
        ax.text((a_ + b_) / 2, y + 0.07, text, fontsize=10, ha="center", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.6))

    def band(y, text):
        ax.text(5.0, y, text, fontsize=10, ha="center", va="center", color=ORANGE, fontweight="bold",
                bbox=dict(fc=LORANGE, ec=ORANGE, boxstyle="round,pad=0.25"))

    band(11.35, "1. Join and authenticate")
    msg(w, c, 10.75, "HELLO (versions, data port, client_nonce)")
    msg(c, w, 10.25, "CHALLENGE (nonce)")
    msg(w, c, 9.75, "AUTH (HMAC of nonce)")
    msg(c, w, 9.25, "WELCOME (worker_id, server_mac)")
    msg(w, c, 8.75, "HEARTBEAT every 1 s until DONE", col=GREY, ls="--")
    band(8.3, "2. Ship the job and plan")
    msg(c, w, 7.7, "JOB_SPEC (cloudpickle)")
    msg(w, c, 7.2, "READY (dataset length, throughput)")
    msg(c, w, 6.7, "PLAN (rank, b_i, offset, peers)")
    msg(c, w, 6.2, "PARAMS (kind init: same weights)")
    msg(w, nb, 5.6, "", col=ORANGE)
    ax.text(3.75, 5.66, "PEER_HELLO (ring link)", fontsize=10, ha="center", va="bottom",
            bbox=dict(fc="white", ec="none", pad=0.6))
    band(5.1, "3. Training steps (repeated)")
    msg(w, nb, 4.45, "", col=ORANGE, style="<|-|>")
    ax.text(3.75, 4.51, "ring: RING_CHUNK", fontsize=10, ha="center", va="bottom",
            bbox=dict(fc="white", ec="none", pad=0.6))
    msg(w, c, 3.85, "PS mode instead: GRAD_PUSH", ls=":")
    msg(c, w, 3.35, "PS mode instead: PARAMS (kind step)", ls=":")
    msg(w, c, 2.75, "METRICS (loss, times)")
    msg(w, c, 2.15, "CKPT_STATE (rank 0, when due)")
    band(1.6, "4. Finish")
    msg(c, w, 0.9, "DONE")
    fig.savefig(OUT / "job_sequence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- F6
def f6():
    """Threads and event loops of the coordinator and a worker."""
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.0)
    ax.axis("off")
    ax.add_patch(Rectangle((0.1, 3.75), 9.8, 3.15, fc="#F6F9FC", ec=BLUE, lw=1.5))
    ax.text(0.3, 6.6, "Coordinator process", fontsize=12, fontweight="bold", color=BLUE, va="center")
    box(ax, 0.35, 4.0, 4.0, 2.25,
        "Event-loop thread (asyncio)\n\nall connections\nheartbeat monitor\ntimers, message routing",
        fs=10.5)
    box(ax, 5.95, 4.0, 3.7, 2.25,
        "Executor threads\n\npickle the job\nbuild and step the\noptimizer (PS)\ntorch.save / load",
        fc=LORANGE, ec=ORANGE, fs=10.5)
    arrow(ax, (4.4, 5.55), (5.9, 5.55), color=ORANGE)
    ax.text(5.15, 5.65, "submit", ha="center", va="bottom", fontsize=10)
    arrow(ax, (5.9, 4.7), (4.4, 4.7), color=ORANGE)
    ax.text(5.15, 4.6, "result", ha="center", va="top", fontsize=10)
    ax.add_patch(Rectangle((0.1, 0.1), 9.8, 3.15, fc="#F5FAF5", ec=GREEN, lw=1.5))
    ax.text(0.3, 2.95, "Worker process", fontsize=12, fontweight="bold", color=GREEN, va="center")
    box(ax, 0.35, 0.35, 4.0, 2.25,
        "Main thread (training)\n\nload batch\nforward / backward\noptimizer step (ring)",
        fc=LGREEN, ec=GREEN, fs=10.5)
    box(ax, 5.95, 0.35, 3.7, 2.25,
        "AsyncRunner thread\n(own asyncio loop)\n\ncontrol connection\nheartbeats\nring send / receive",
        fc=LGREEN, ec=GREEN, fs=10.5)
    arrow(ax, (4.4, 1.9), (5.9, 1.9), color=GREEN)
    ax.text(5.15, 2.0, "run(coro)", ha="center", va="bottom", fontsize=10)
    arrow(ax, (5.9, 1.05), (4.4, 1.05), color=GREEN)
    ax.text(5.15, 0.95, "result", ha="center", va="top", fontsize=10)
    arrow(ax, (7.8, 2.65), (3.0, 3.95), color=GREY, style="<|-|>")
    ax.text(5.6, 3.45, "TCP control connection", fontsize=10, ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=1.5))
    fig.savefig(OUT / "thread_model.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- F7
def f7():
    """Illustrative timeline: sync PS (barrier) against async PS (no barrier)."""
    fast, slow, xch, end = 1.0, 4.0, 0.25, 8.6
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    names = ["Worker 0", "Worker 1", "Worker 2 (slow)"]

    def bar(ax, row, x, width, fc, ec, hatch=None):
        ax.add_patch(Rectangle((x, row - 0.32), width, 0.64, fc=fc, ec=ec, lw=1, hatch=hatch))

    ax = axes[0]
    ax.set_title("Synchronous PS: every step waits at a barrier", fontsize=11, loc="left")
    t = 0.0
    while t + slow + xch <= end:
        for row in range(3):
            d = slow if row == 2 else fast
            bar(ax, row, t, d, LBLUE, BLUE)
            if d < slow:
                bar(ax, row, t + d, slow - d, "white", "#999999", hatch="///")
            bar(ax, row, t + slow, xch, LORANGE, ORANGE)
        t += slow + xch
        ax.axvline(t, color="#B00020", lw=1.2, ls="--")
    ax = axes[1]
    ax.set_title("Asynchronous PS: push, receive new parameters, continue", fontsize=11, loc="left")
    for row in range(3):
        d = slow if row == 2 else fast
        t = 0.0
        while t + d + xch <= end:
            bar(ax, row, t, d, LBLUE, BLUE)
            bar(ax, row, t + d, xch, LORANGE, ORANGE)
            t += d + xch
    ax.annotate("6 updates were applied meanwhile:\nstaleness 6 > 4, push dropped",
                xy=(slow + xch / 2, 2.0), xytext=(4.6, 0.85), fontsize=9.5, color="#B00020",
                arrowprops=dict(arrowstyle="->", color="#B00020"),
                bbox=dict(fc="white", ec="#B00020", boxstyle="round,pad=0.25"), zorder=5)
    for ax in axes:
        ax.set_xlim(0, end)
        ax.set_ylim(2.6, -0.6)
        ax.set_yticks(range(3), names, fontsize=10)
        ax.set_xticks([])
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel("time (schematic, not measured)", fontsize=10)
    handles = [Rectangle((0, 0), 1, 1, fc=LBLUE, ec=BLUE), Rectangle((0, 0), 1, 1, fc=LORANGE, ec=ORANGE),
               Rectangle((0, 0), 1, 1, fc="white", ec="#999999", hatch="///")]
    fig.legend(handles, ["compute", "push + new parameters", "idle at barrier"], loc="lower center",
               ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.55, -0.04))
    fig.tight_layout()
    fig.savefig(OUT / "sync_vs_async.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    f1(); f2(); f3(); f4(); f5(); f6(); f7()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
