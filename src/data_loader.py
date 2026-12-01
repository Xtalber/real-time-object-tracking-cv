"""Data loader for Real-Time Object Tracking (Penn-Fudan Pedestrian Sequence)."""
from pathlib import Path
import re
import zipfile
import requests

URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"


def _parse_annotation(txt_path: Path) -> list[list[float]]:
    content = txt_path.read_text(encoding="utf-8", errors="ignore")
    boxes = []
    for m in re.finditer(r"Bounding box for object \d+.*?\((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)", content):
        boxes.append([float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))])
    return boxes


def load_data(data_dir: Path | None = None) -> list[dict]:
    base = Path(data_dir) if data_dir else Path("data/raw")
    base.mkdir(parents=True, exist_ok=True)
    root = base / "PennFudanPed"
    if not (root / "PNGImages").exists():
        zip_path = base / "PennFudanPed.zip"
        if not zip_path.exists():
            resp = requests.get(URL, timeout=120)
            resp.raise_for_status()
            zip_path.write_bytes(resp.content)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(base)
    img_dir = root / "PNGImages"
    ann_dir = root / "Annotation"
    samples = []
    for img_path in sorted(img_dir.glob("*.png")):
        ann_path = ann_dir / f"{img_path.stem}.txt"
        if ann_path.exists():
            boxes = _parse_annotation(ann_path)
            if boxes:
                samples.append({"image_path": img_path, "boxes": boxes})
    return samples
