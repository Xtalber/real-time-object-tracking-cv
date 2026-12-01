# Real-Time Object Tracking

Multi-object pedestrian tracking pipeline combining Faster R-CNN detections with IoU-velocity frame association.

## Project Architecture

```text
real-time-object-tracking-cv/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** Penn-Fudan Pedestrian Sequence Dataset
- **Source:** UPenn `PennFudanPed` (170 annotated pedestrian frames evaluated as sequential tracking frames)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Frames:** `170`
- **Total Boxes:** `423`
- **Avg Objects Per Frame:** `2.488`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `IoUTracker_FasterRCNN`

| Model | precision_at_iou50 | recall_at_iou50 | mota_proxy | mean_iou | total_tracks_created |
|---|---:|---:|---:|---:|---:|
| IoUTracker_FasterRCNN | 0.4923 | 1.0 | -0.0312 | 0.9281 | 53 |

## Visualizations

### Eda Density Hist
![eda_density_hist](reports/figures/eda_density_hist.png)

### Eda Frame Counts
![eda_frame_counts](reports/figures/eda_frame_counts.png)

### Tracking Metrics
![tracking_metrics](reports/figures/tracking_metrics.png)

### Tracking Sample
![tracking_sample](reports/figures/tracking_sample.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/real-time-object-tracking-cv.git
cd real-time-object-tracking-cv
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- IoU + linear velocity association can lose identity during prolonged full occlusions.
- Evaluated on sequential PennFudanPed frames rather than high-FPS continuous video streams.

## Future Improvements

- Integrate Kalman Filter state estimation and Re-ID appearance embeddings (DeepSORT / ByteTrack).
- Add live webcam/RTSP stream processing with TensorRT acceleration.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps (`2026-12-01`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
