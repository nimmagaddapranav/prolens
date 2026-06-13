"""
frame_extraction.py — Frame sampling and temporal averaging.

Temporal averaging of N frames sharpens static elements (court lines)
while blurring out moving objects (players, shuttlecock). This is
critical for reliable line detection.
"""

import cv2
import numpy as np
from typing import Optional


def temporal_average(video_path: str, n_frames: int = 50,
                     start_sec: float = 2.0,
                     sample_strategy: str = "uniform") -> np.ndarray:
    """
    Compute temporal average of N frames from video.
    
    Static elements (court lines, walls) become sharp.
    Moving elements (players) become ghostly/blurred → less interference.
    
    Args:
        video_path: path to video file
        n_frames: number of frames to average
        start_sec: skip first N seconds (often has camera settling)
        sample_strategy: "uniform" (evenly spaced) or "random"
        
    Returns:
        Averaged frame as BGR uint8 image
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = int(start_sec * fps)
    
    # Determine which frames to sample
    available = total_frames - start_frame
    if available < n_frames:
        n_frames = max(available, 1)
    
    if sample_strategy == "uniform":
        indices = np.linspace(start_frame, total_frames - 1, n_frames, dtype=int)
    elif sample_strategy == "random":
        indices = np.sort(np.random.choice(
            range(start_frame, total_frames), size=n_frames, replace=False
        ))
    else:
        raise ValueError(f"Unknown strategy: {sample_strategy}")
    
    # Accumulate in float64
    accumulator = None
    count = 0
    
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        
        if accumulator is None:
            accumulator = np.zeros_like(frame, dtype=np.float64)
        
        accumulator += frame.astype(np.float64)
        count += 1
    
    cap.release()
    
    if count == 0:
        raise RuntimeError(f"Could not read any frames from {video_path}")
    
    avg = (accumulator / count).astype(np.uint8)
    return avg


def temporal_median(video_path: str, n_frames: int = 30,
                    start_sec: float = 2.0) -> np.ndarray:
    """
    Compute temporal median — even better at removing players.
    Median completely eliminates objects that aren't present in >50% of frames.
    More memory-intensive but produces cleaner background.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = int(start_sec * fps)
    
    available = total_frames - start_frame
    n_frames = min(n_frames, available)
    
    indices = np.linspace(start_frame, total_frames - 1, n_frames, dtype=int)
    
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    
    cap.release()
    
    if not frames:
        raise RuntimeError(f"Could not read any frames from {video_path}")
    
    # Stack and compute median
    stack = np.stack(frames, axis=0)  # (N, H, W, 3)
    median = np.median(stack, axis=0).astype(np.uint8)
    return median


def extract_single_frame(video_path: str, frame_idx: int = 100) -> np.ndarray:
    """Extract a single frame from video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        raise RuntimeError(f"Cannot read frame {frame_idx} from {video_path}")
    
    return frame


def get_video_info(video_path: str) -> dict:
    """Get basic video metadata."""
    cap = cv2.VideoCapture(video_path)
    info = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    info['duration_sec'] = info['total_frames'] / info['fps'] if info['fps'] > 0 else 0
    cap.release()
    return info
