"""Build the vector figures from archived trajectories and learning records.

Run python -B plot.py in this directory. All traces are physical outputs.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE / "study"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
BLUE = "#00659a"
ORANGE = "#b34514"
INK = "#172f3c"
MID = "#4c6472"
GRAY = "#72637f"
GRID = "#dce4e9"
FILL = "#dce4e8"
EDGE = "#81929e"

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 7.5,
        "axes.labelsize": 8,
        "mathtext.fontset": "dejavuserif",
        "axes.labelcolor": INK,
        "axes.linewidth": 0.55,
        "axes.edgecolor": MID,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "axes.labelpad": 1.5,
        "legend.fontsize": 7.4,
        "legend.frameon": False,
        "legend.handlelength": 2.15,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 1.25,
        "legend.borderaxespad": 0.0,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "butt",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
DASH = (0, (3.3, 1.6))


def read(task, name):
    return np.genfromtxt(ROOT / task / name, delimiter=",", names=True, encoding="utf-8")


def export(f, name):
    f.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(f)


def points(a, data, period, stop, c, m):
    # The trace format is [t, tracking error, DSM, S, gap, y, g, rho].
    t = data[:, 0]
    ii = np.searchsorted(t, np.arange(period, stop + 0.01, period))
    assert np.allclose(t[ii], np.arange(period, stop + 0.01, period))
    a.plot(
        *data[ii, 5:7].T, ls="none", marker=m, color=c, mec=c, mfc="white", ms=3.1, mew=0.8, zorder=5
    )


def trajectory_axes(f, box):
    a = f.add_axes(box)
    a.set_axisbelow(True)
    a.grid(True, linewidth=0.38, color=GRID)
    return a


def endpoints(a, start, target):
    a.plot(*start, "o", ms=3.6, mec="white", mew=0.45, color=INK, zorder=7)
    a.plot(*target, "*", ms=6.1, mec="white", mew=0.4, color=INK, zorder=7)


def mark_terminal(a, data):
    a.plot(*data[-1, 5:7], marker="x", color="white", ms=5.9, mew=2.2, zorder=5.5)
    a.plot(*data[-1, 5:7], marker="x", color=ORANGE, ms=5.1, mew=1.15, zorder=6)


def arm_trajectory():
    f = plt.figure(figsize=(3.4, 1.95))
    a = trajectory_axes(f, [0.14, 0.194, 0.827, 0.657])
    # The configuration-space constraint uses the elbow and the tip.
    x = np.linspace(-2.6, 2.6, 721)
    y = np.linspace(-0.45, 2.45, 501)
    q1, q2 = np.meshgrid(x, y)
    ex, ey = np.cos(q1), np.sin(q1)
    tx, ty = ex + 0.8 * np.cos(q1 + q2), ey + 0.8 * np.sin(q1 + q2)
    margin = np.minimum(1.45 - 0.35 * ey**2 - ex, 1.45 - 0.35 * ty**2 - tx)
    a.contourf(x, y, margin, levels=[-10.0, 0.0], colors=[FILL])
    a.contour(x, y, margin, levels=[0.0], colors=EDGE, linewidths=0.65)
    a.set_xlim(-2.6, 2.6)
    a.set_ylim(-0.45, 2.45)
    a.set_xticks([-2, -1, 0, 1, 2])
    a.set_yticks([0, 1, 2])
    a.set_xlabel(r"$q_1$ (rad)")
    a.set_ylabel(r"$q_2$ (rad)")
    a.text(-0.28, 0.56, "Forbidden", ha="center", color=MID, fontsize=7)
    with np.load(ROOT / "arm" / "policy_traces.npz") as z:
        goal, hjb = z["refit_0_2"], z["refit_100_2"]
    a.plot(*goal[:, 5:7].T, color=ORANGE, ls=DASH, lw=1.1, zorder=3)
    mark_terminal(a, goal)
    a.plot(*hjb[:, 5:7].T, color=BLUE, lw=1.3, zorder=3)
    points(a, hjb, 2.5, 12.5, BLUE, "o")
    endpoints(a, goal[0, 5:7], (-2.2, 0.0))
    a.text(2.16, -0.35, "Start", ha="center", fontsize=6.8)
    a.text(-2.16, -0.35, "Goal", ha="center", fontsize=6.8)
    handles = [
        Line2D([], [], color=ORANGE, ls=DASH, lw=1.1, label="Goal-directed"),
        Line2D([], [], color=BLUE, marker="o", ms=3.1, mfc="white", lw=1.3, label="HJB-trained"),
    ]
    f.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.522, 1.001), ncol=2)
    export(f, "arm")


def uav_trajectories():
    f = plt.figure(figsize=(7.0, 1.95))
    with np.load(BASE / "uav" / "task03.npz") as env:
        obstacles = [env["obstacle"], np.array([[0.0, 0.0, 1.0]])]
        lo, hi = env["low"], env["high"]
    for k, (filename, goal_key, hjb_key) in enumerate([
        ("policy_traces.npz", "refit_0_2", "refit_100_2"),
        ("passage_traces.npz", "Goal", "HJB"),
    ]):
        a = trajectory_axes(f, [0.072 + k*0.499, 0.21, 0.414, 0.616])
        with np.load(ROOT / "uav" / filename) as z:
            goal, hjb = z[goal_key], z[hjb_key]
        for x, y, r in obstacles[k]:
            a.add_patch(Circle((x, y), r, edgecolor=EDGE, facecolor=FILL, lw=0.65))
        a.set_xlim(lo[0], hi[0])
        a.set_ylim(lo[1], hi[1])
        a.set_xticks([-4, -2, 0, 2, 4])
        a.set_yticks([-2, -1, 0, 1, 2])
        a.set_aspect("equal", adjustable="box")
        a.set_xlabel(r"$y_1$ (m)")
        a.set_ylabel(r"$y_2$ (m)")
        a.text(0.029, 0.95, "(b)" if k else "(a)", va="top", transform=a.transAxes, fontsize=8)
        a.plot(*hjb[:, 5:7].T, color=BLUE, lw=1.3, zorder=3)
        a.plot(*goal[:, 5:7].T, color=ORANGE, ls=DASH, lw=1.0, zorder=4)
        points(a, goal, 5, 20 if k else 30, ORANGE, "s")
        points(a, hjb, 5, 20 if k else 15, BLUE, "o")
        if k:
            mark_terminal(a, goal)
            a.annotate(
                "45 s", xy=goal[-1, 5:7], xytext=(-2.03, -0.97), ha="center", color=ORANGE,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.5, shrinkB=4), fontsize=7.2,
            )
        endpoints(a, goal[0, 5:7], (4.2, 0.0))
        a.text(-4.18, 0.36, "Start", ha="center", fontsize=6.8)
        a.text(4.18, -0.59, "Goal", ha="center", fontsize=6.8)
    handles = [
        Line2D([], [], color=ORANGE, ls=DASH, marker="s", ms=3.1, mfc="white", lw=1.0, label="Goal-directed"),
        Line2D([], [], color=BLUE, marker="o", ms=3.1, mfc="white", lw=1.3, label="HJB-trained"),
    ]
    f.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 1.001), ncol=2)
    export(f, "uav")


def curves(f, boxes):
    axes = [f.add_axes(box) for box in boxes]
    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.set_axisbelow(True)
        a.grid(axis="y", lw=0.4, color=GRID)
    return axes


def learning():
    f = plt.figure(figsize=(3.4, 1.85))
    axes = curves(f, [[0.127, 0.214, 0.337, 0.552], [0.618, 0.214, 0.337, 0.552]])
    for k, (task, name) in enumerate([("uav", "Aerial vehicle"), ("arm", "Manipulator")]):
        a = axes[k]
        data = read(task, "refit_curve.csv")
        x = np.log1p(data["round"])
        for key, c, ls, lab in [
            ("train_J", BLUE, "-", "Training mean $J$"),
            ("val_J", ORANGE, DASH, "Validation mean $J$"),
        ]:
            a.plot(x, data[key], lw=1.1, ls=ls, c=c, label=lab)
        ticks = np.array([0, 1, 5, 20, 100])
        a.set_xticks(np.log1p(ticks), ticks)
        a.set_xlim(-0.06, np.log1p(100) + 0.11)
        a.set_xlabel(r"Update $j$")
        a.set_title(name, pad=3, fontsize=7.7)
        if not k:
            a.set_ylim(850, 1600)
            a.set_yticks([900, 1100, 1300, 1500])
        else:
            a.set_ylim(30, 205)
            a.set_yticks([40, 90, 140, 190])
    f.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.52, 1.002), ncol=2
    )
    export(f, "learning")


def control():
    """Output norm and retrospective storage excess along the example trajectories."""
    from matplotlib.ticker import NullLocator

    f = plt.figure(figsize=(7, 2.05))
    axes = curves(f, [[x, 0.198, 0.166, 0.585] for x in [0.069, 0.310, 0.567, 0.810]])
    for index, (task, label, unit) in enumerate(
        [("uav", "Aerial vehicle", "m"), ("arm", "Manipulator", "rad")]
    ):
        ax = axes[index]
        gap = axes[index + 2]
        with np.load(ROOT / task / "policy_traces.npz") as z:
            methods = [("refit_100_2", BLUE, "-", "HJB")]
            methods.append(("refit_0_2", ORANGE, DASH, "Goal QP"))
            for key, color, ls, name in methods:
                data = z[key]
                t = data[:, 0]
                y = data[:, 5:7] if task == "arm" else data[:, 5:8]
                target = np.array([-2.2, 0.0]) if task == "arm" else np.array([4.2, 0.0, 1.5])
                np.testing.assert_allclose(
                    np.linalg.norm(y - target, axis=1), data[:, 1], atol=1.0e-12
                )
                assert np.all(data[:, 1] > 0)
                ax.semilogy(t, data[:, 1], color=color, ls=ls, lw=1.12, label=name)
            for rule, color, ls, name in [
                (0, GRAY, (0, (1.4, 1.15)), "No reset"),
                (1, ORANGE, DASH, "Latest"),
                (2, BLUE, "-", "Joint"),
            ]:
                data = z[f"refit_100_{rule}"]
                assert np.all(data[:, 4] > 0)
                if task == "arm" and rule == 2:
                    # Resolve the sawtooth on the 20 ms grid, show reset samples as a line.
                    gap.semilogy(data[:, 0], data[:, 4], color="#aacfe4", lw=0.35, zorder=1.6)
                    gap.semilogy(
                        data[::10, 0], data[::10, 4], color=color, ls=ls, lw=1.05, label=name
                    )
                else:
                    gap.semilogy(data[:, 0], data[:, 4], color=color, ls=ls, lw=1.14, label=name)
        ax.set_ylim(4.0e-9, 20.0)
        ax.set_yticks([1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0])
        if task == "uav":
            gap.set_ylim(0.001, 0.043)
            gap.set_yticks([0.001, 0.003, 0.01, 0.03], ["0.001", "0.003", "0.01", "0.03"])
        else:
            gap.set_ylim(1.0e-7, 0.05)
            gap.set_yticks([1.0e-7, 1.0e-5, 1.0e-3, 1.0e-2])
        for panel, group in [(ax, 0), (gap, 2)]:
            panel.set_xlim(0, t[-1])
            panel.set_xticks([0, 15, 30, 45] if task == "uav" else [0, 10, 20, 30, 40])
            panel.yaxis.set_minor_locator(NullLocator())
            panel.set_xlabel(r"$t$ (s)")
            panel.set_title("(" + "abcd"[index + group] + ") " + label, pad=3, fontsize=7.9)
        ax.set_ylabel(r"$\Vert y-r\Vert$ (" + unit + ")", labelpad=0.4)
        gap.set_ylabel(r"$S-V_{\vartheta}$", labelpad=0.5)
    h, l = axes[1].get_legend_handles_labels()
    f.legend(h[::-1], l[::-1], loc="upper center", bbox_to_anchor=(0.257, 1.0), ncol=2)
    f.legend(
        *axes[2].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.754, 1.0), ncol=3
    )
    export(f, "control")


if __name__ == "__main__":
    uav_trajectories()
    arm_trajectory()
    control()
    learning()
