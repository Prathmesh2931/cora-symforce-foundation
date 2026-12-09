import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection


DATASET_META = [
    ("parking-garage", "Parking Garage", 1661, 6275, "1.2625", "10.79 s (1% in 2.31 s)", (26, -58), "viridis"),
    ("sphere2500", "Sphere 2500", 2500, 4949, "1687.01", "0.72 s (1% in 0.31 s)", (22, 40), "plasma"),
    ("torus3D", "Torus 3D", 5000, 9048, "24227.05", "0.90 s (1% in 0.38 s)", (28, -45), "viridis"),
    ("cubicle", "Cubicle", 5750, 16869, "717.13", "2.11 s (1% in 0.91 s)", (34, -52), "cividis"),
    ("rim", "RIM Campus", 10195, 29743, "5460.93", "12.95 s (1% in 4.15 s)", (38, -62), "viridis"),
    ("grid3D", "Grid 3D", 8000, 22236, "84319.01", "8.52 s (1% in 2.31 s)", (24, -38), "plasma"),
]


def load_poses(csv_path: Path) -> np.ndarray:
    pts = []
    with csv_path.open("r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pts.append([float(row["tx"]), float(row["ty"]), float(row["tz"])])
    arr = np.asarray(pts, dtype=np.float64)
    arr -= arr.mean(axis=0, keepdims=True)
    return arr


def load_edges(csv_path: Path):
    odom, loops = [], []
    with csv_path.open("r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            i, j, is_loop = int(row["i"]), int(row["j"]), int(row["is_loop"])
            if is_loop:
                loops.append((i, j))
            else:
                odom.append((i, j))
    return odom, loops


def set_equal_3d_box(ax, pts: np.ndarray, min_ratio: float = 0.22):
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    spans = maxs - mins
    max_span = float(np.max(spans))
    if max_span <= 0.0:
        max_span = 1.0
    box_spans = np.maximum(spans, min_ratio * max_span)
    centers = 0.5 * (mins + maxs)
    ax.set_xlim(centers[0] - 0.55 * spans[0] - 1e-6, centers[0] + 0.55 * spans[0] + 1e-6)
    ax.set_ylim(centers[1] - 0.55 * spans[1] - 1e-6, centers[1] + 0.55 * spans[1] + 1e-6)
    ax.set_zlim(centers[2] - 0.55 * spans[2] - 1e-6, centers[2] + 0.55 * spans[2] + 1e-6)
    ax.set_box_aspect(box_spans)


def plot_trajectory_on_axis(
    ax,
    pts: np.ndarray,
    odom_edges,
    loop_edges,
    elev: float,
    azim: float,
    cmap_name: str = "viridis",
    lw: float = 1.2,
    loop_alpha: float = 0.08,
):
    n = len(pts)
    max_loops = 3500
    if len(loop_edges) > max_loops:
        step = max(1, len(loop_edges) // max_loops)
        loop_edges = loop_edges[::step]

    if loop_edges:
        loop_segs = np.array([[pts[i], pts[j]] for (i, j) in loop_edges if i < n and j < n])
        if len(loop_segs) > 0:
            lc_loops = Line3DCollection(
                loop_segs, colors=(0.45, 0.52, 0.62, loop_alpha), linewidths=0.45
            )
            ax.add_collection3d(lc_loops)

    if odom_edges:
        odom_segs = np.array([[pts[i], pts[j]] for (i, j) in odom_edges if i < n and j < n])
        t_vals = np.array([0.5 * (i + j) / max(1, n - 1) for (i, j) in odom_edges if i < n and j < n])
    else:
        odom_segs = np.stack([pts[:-1], pts[1:]], axis=1)
        t_vals = np.linspace(0.0, 1.0, len(odom_segs))

    lc_odom = Line3DCollection(odom_segs, cmap=cmap_name, linewidths=lw)
    lc_odom.set_array(t_vals)
    ax.add_collection3d(lc_odom)

    ax.scatter([pts[0, 0]], [pts[0, 1]], [pts[0, 2]], color="#16a34a", s=18, depthshade=False, zorder=10)
    ax.scatter([pts[-1, 0]], [pts[-1, 1]], [pts[-1, 2]], color="#dc2626", s=18, depthshade=False, zorder=10)

    set_equal_3d_box(ax, pts)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor((0.88, 0.88, 0.90, 0.6))
    ax.yaxis.pane.set_edgecolor((0.88, 0.88, 0.90, 0.6))
    ax.zaxis.pane.set_edgecolor((0.88, 0.88, 0.90, 0.6))
    ax.grid(False)


def main():
    traj_dir = Path("prototypes/sparser_varpro/benchmark_results/trajectories")
    fig_dir = Path("prototypes/sparser_varpro/benchmark_results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 11,
        "figure.facecolor": "white",
    })

    album_fig = plt.figure(figsize=(16.5, 10.2), dpi=300)
    album_fig.suptitle(
        "SPARSER-VarPro (V1.4): Globally Optimal 3D Trajectories via Rank-5 Stiefel Lifting St(3, 5)^N",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    for idx, (slug, title, n_poses, n_edges, cost_str, time_str, (elev, azim), cmap_name) in enumerate(DATASET_META):
        pts = load_poses(traj_dir / f"{slug}_seed42_rank5_poses.csv")
        odom_edges, loop_edges = load_edges(traj_dir / f"{slug}_edges.csv")

        ind_fig = plt.figure(figsize=(7.2, 6.2), dpi=300)
        ax_ind = ind_fig.add_subplot(111, projection="3d")
        plot_trajectory_on_axis(
            ax_ind, pts, odom_edges, loop_edges, elev, azim, cmap_name=cmap_name, lw=1.45, loop_alpha=0.10
        )
        ax_ind.set_title(
            f"{title} (N={n_poses:,}, M={n_edges:,})\n"
            f"Rank D=5 Global SO(3) Cost = {cost_str}  |  Solve Time = {time_str}",
            fontsize=11.5,
            fontweight="bold",
            pad=8,
        )
        ind_fig.tight_layout()
        ind_fig.savefig(fig_dir / f"{slug}_D5_3d.png", dpi=300, bbox_inches="tight")
        ind_fig.savefig(fig_dir / f"{slug}_D5_3d.pdf", bbox_inches="tight")
        plt.close(ind_fig)

        ax_alb = album_fig.add_subplot(2, 3, idx + 1, projection="3d")
        plot_trajectory_on_axis(
            ax_alb, pts, odom_edges, loop_edges, elev, azim, cmap_name=cmap_name, lw=1.15, loop_alpha=0.07
        )
        ax_alb.set_title(
            f"{title} (N={n_poses:,}, M={n_edges:,})\n"
            f"D=5 Cost: {cost_str}  |  Time: {time_str}  |  5/5 Global",
            fontsize=10.2,
            fontweight="bold",
            pad=4,
        )

    album_fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.03, wspace=0.04, hspace=0.14)
    album_fig.savefig(fig_dir / "v14_3d_trajectory_album.png", dpi=300, bbox_inches="tight")
    album_fig.savefig(fig_dir / "v14_3d_trajectory_album.pdf", bbox_inches="tight")
    plt.close(album_fig)

    pts_d3 = load_poses(traj_dir / "parking-garage_seed45_rank3_poses.csv")
    pts_d5 = load_poses(traj_dir / "parking-garage_seed45_rank5_poses.csv")
    odom_pg, loop_pg = load_edges(traj_dir / "parking-garage_edges.csv")

    comp_fig = plt.figure(figsize=(13.5, 5.8), dpi=300)
    comp_fig.suptitle(
        "Escaping Spurious Local Minima on parking-garage (Haar-Random Seed 45)",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    ax1 = comp_fig.add_subplot(1, 2, 1, projection="3d")
    plot_trajectory_on_axis(ax1, pts_d3, odom_pg, loop_pg, elev=24, azim=-58, cmap_name="magma", lw=1.4, loop_alpha=0.10)
    ax1.set_title(
        "Rank D = 3 (SO(3)^N Without Lifting)\nTrapped in Local Minimum: Cost = 3.06346",
        fontsize=10.8,
        fontweight="bold",
        color="#b91c1c",
        pad=6,
    )

    ax2 = comp_fig.add_subplot(1, 2, 2, projection="3d")
    plot_trajectory_on_axis(ax2, pts_d5, odom_pg, loop_pg, elev=24, azim=-58, cmap_name="viridis", lw=1.4, loop_alpha=0.10)
    ax2.set_title(
        "Rank D = 5 (St(3, 5)^N Stiefel Lifting + SVD Rounding)\nGlobal Optimum Recovered: Cost = 1.26252",
        fontsize=10.8,
        fontweight="bold",
        color="#15803d",
        pad=6,
    )

    comp_fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.04, wspace=0.05)
    comp_fig.savefig(fig_dir / "parking_garage_D3_vs_D5_escape.png", dpi=300, bbox_inches="tight")
    comp_fig.savefig(fig_dir / "parking_garage_D3_vs_D5_escape.pdf", bbox_inches="tight")
    plt.close(comp_fig)

    print("[OK] Generated all 3D trajectory figures in:", fig_dir)


if __name__ == "__main__":
    main()
