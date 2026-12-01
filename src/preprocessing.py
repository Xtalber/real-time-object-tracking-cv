"""Sequence preparation for multi-object tracking."""
def prepare_data(samples: list[dict], max_frames: int = 20):
    return samples[:max_frames]
