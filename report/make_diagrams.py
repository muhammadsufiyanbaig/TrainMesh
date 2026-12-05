"""Draw the four architecture diagrams (F1-F4) for the TrainMesh report.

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


if __name__ == "__main__":
    f1(); f2(); f3(); f4()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
