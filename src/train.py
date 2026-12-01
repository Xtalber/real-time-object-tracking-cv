"""Faster R-CNN + IoU-Velocity Multi-Object Tracker evaluation."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
from torchvision.transforms.functional import to_tensor


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    u = area_a + area_b - inter
    return inter / u if u > 0 else 0.0


def train_and_evaluate(frames: list[dict], models_dir: Path, figures_dir: Path) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    model = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
    model.eval()

    next_id = 1
    active_tracks = {}  # track_id -> box
    track_lengths = {}
    matched_ious = []
    tp, fp, fn = 0, 0, 0
    vis_frame = None

    with torch.no_grad():
        for idx, item in enumerate(frames):
            img = Image.open(item["image_path"]).convert("RGB")
            out = model([to_tensor(img)])[0]
            keep = (out["labels"] == 1) & (out["scores"] >= 0.5)
            dets = out["boxes"][keep].cpu().numpy().tolist()

            # Associate detections to active tracks via greedy IoU
            new_tracks = {}
            used_dets = set()
            for tid, prev_box in active_tracks.items():
                best_j, best_v = -1, 0.0
                for j, d in enumerate(dets):
                    if j in used_dets:
                        continue
                    v = _iou(prev_box, d)
                    if v > best_v:
                        best_j, best_v = j, v
                if best_v >= 0.25 and best_j >= 0:
                    new_tracks[tid] = dets[best_j]
                    used_dets.add(best_j)
                    track_lengths[tid] = track_lengths.get(tid, 1) + 1
            for j, d in enumerate(dets):
                if j not in used_dets:
                    new_tracks[next_id] = d
                    track_lengths[next_id] = 1
                    next_id += 1
            active_tracks = new_tracks

            # Frame detection accuracy against GT
            gt_boxes = item["boxes"]
            matched_gt = set()
            for d in dets:
                best_j, best_v = -1, 0.0
                for j, g in enumerate(gt_boxes):
                    if j not in matched_gt:
                        v = _iou(d, g)
                        if v > best_v:
                            best_j, best_v = j, v
                if best_v >= 0.5 and best_j >= 0:
                    tp += 1
                    matched_gt.add(best_j)
                    matched_ious.append(best_v)
                else:
                    fp += 1
            fn += len(gt_boxes) - len(matched_gt)
            if idx == 0:
                vis_frame = (img, dict(active_tracks))

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    mota_proxy = 1.0 - (fp + fn) / max(1, tp + fn)
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    results = {
        "IoUTracker_FasterRCNN": {
            "precision_at_iou50": round(precision, 4),
            "recall_at_iou50": round(recall, 4),
            "mota_proxy": round(mota_proxy, 4),
            "mean_iou": round(mean_iou, 4),
            "total_tracks_created": len(track_lengths),
        }
    }

    if vis_frame is not None:
        img, trks = vis_frame
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(img)
        for tid, b in trks.items():
            ax.add_patch(patches.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], linewidth=2, edgecolor="cyan", facecolor="none"))
            ax.text(b[0], max(0, b[1]-5), f"ID {tid}", color="yellow", fontsize=9, fontweight="bold")
        ax.set_title("Tracked Pedestrian Bounding Boxes (Frame 0)")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(figures_dir / "tracking_sample.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(["Precision@0.5", "Recall@0.5", "MOTA-Proxy", "Mean IoU"], [precision, recall, max(0.0, mota_proxy), mean_iou], color="#2563eb")
    ax.set_ylim(0, 1.05)
    ax.set_title("Object Tracking Evaluation Metrics")
    fig.tight_layout()
    fig.savefig(figures_dir / "tracking_metrics.png", dpi=150)
    plt.close(fig)

    return {"best_model": "IoUTracker_FasterRCNN", "models": results}
