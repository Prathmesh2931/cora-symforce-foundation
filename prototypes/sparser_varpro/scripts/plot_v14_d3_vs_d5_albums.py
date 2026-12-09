import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_v14_trajectories import load_poses, load_edges, plot_trajectory_on_axis

DATASET_META_SEED45 = [
    ("parking-garage", "Parking Garage", 1661, 6275, "3.0635 (Trapped)", "1.2625 (Global)", "3.95 s", "10.45 s", (26, -58)),
    ("sphere2500", "Sphere 2500", 2500, 4949, "1687.01 (Global)", "1687.01 (Global)", "0.49 s", "0.77 s", (22, 40)),
    ("torus3D", "Torus 3D", 5000, 9048, "24227.05 (Global)", "24227.05 (Global)", "0.79 s", "0.91 s", (28, -45)),
    ("cubicle", "Cubicle", 5750, 16869, "717.13 (Global)", "717.13 (Global)", "1.46 s", "6.20 s", (34, -52)),
    ("rim", "RIM Campus", 10195, 29743, "5460.90 (Global)", "5460.93 (Global)", "4.04 s", "33.50 s", (38, -62)),
    ("grid3D", "Grid 3D", 8000, 22236, "84319.01 (Global)", "84319.01 (Global)", "16.53 s", "21.00 s", (24, -38)),
]

def render_album(rank: int, out_stem: str, suptitle: str, cmap_default: str):
    traj_dir = Path("prototypes/sparser_varpro/benchmark_results/trajectories")
    fig_dir = Path("prototypes/sparser_varpro/benchmark_results/figures")
    fig = plt.figure(figsize=(16.5, 10.2), dpi=300)
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=0.97)

    for idx, (slug, title, n_p, n_e, c_d3, c_d5, t_d3, t_d5, (elev, azim)) in enumerate(DATASET_META_SEED45):
        pts = load_poses(traj_dir / f"{slug}_seed45_rank{rank}_poses.csv")
        odom_edges, loop_edges = load_edges(traj_dir / f"{slug}_edges.csv")
        cost_lbl = c_d3 if rank == 3 else c_d5
        time_lbl = t_d3 if rank == 3 else t_d5
        is_trapped = (rank == 3 and slug == "parking-garage")
        cmap = "magma" if is_trapped else cmap_default

        ax = fig.add_subplot(2, 3, idx + 1, projection="3d")
        plot_trajectory_on_axis(ax, pts, odom_edges, loop_edges, elev, azim, cmap_name=cmap, lw=1.15, loop_alpha=0.07)
        ax.set_title(
            f"{title} (N={n_p:,}, M={n_e:,})\n"
            f"D={rank} Cost: {cost_lbl}  |  Time: {time_lbl}",
            fontsize=10.0,
            fontweight="bold",
            color="#b91c1c" if is_trapped else "#111827",
            pad=4,
        )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.03, wspace=0.04, hspace=0.14)
    fig.savefig(fig_dir / f"{out_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{out_stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_stem}.pdf and {out_stem}.png")

if __name__ == "__main__":
    render_album(
        3,
        "v14_3d_trajectory_album_D3",
        "SPARSER-VarPro (V1.4): Unlifted Rank D = 3 (SO(3)^N) 3D Trajectories (Seed 45 — Note parking-garage Trap)",
        "cividis",
    )
    render_album(
        5,
        "v14_3d_trajectory_album",
        "SPARSER-VarPro (V1.4): Globally Optimal Rank D = 5 (St(3, 5)^N) 3D Trajectories (Seed 45 — 6/6 Global)",
        "viridis",
    )
