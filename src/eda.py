"""Exploratory Data Analysis for Real-Time Object Tracking."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_eda(samples: list[dict], figures_dir: Path) -> dict:
    figures_dir.mkdir(parents=True, exist_ok=True)
    counts = [len(s["boxes"]) for s in samples]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(len(counts)), counts, color="#2563eb", linewidth=1.2)
    ax.set_title("Objects per Frame Across Sequence")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Ground-Truth Pedestrians")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_frame_counts.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(counts, bins=range(1, max(counts) + 2), color="#0ea5e9", edgecolor="white", align="left")
    ax.set_title("Object Density Distribution")
    ax.set_xlabel("Objects per Frame")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_density_hist.png", dpi=150)
    plt.close(fig)

    return {"n_frames": len(samples), "total_boxes": sum(counts), "avg_objects_per_frame": round(sum(counts) / len(samples), 3)}
