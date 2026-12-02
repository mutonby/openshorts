"""Scene-local ball and athlete tracking with the host's installed model."""

import logging
import math
import os
import threading
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path

log = logging.getLogger(__name__)

MIN_CONFIDENCE = 0.35
MAX_GAP_SECONDS = 0.75
MAX_INPUT_WIDTH = 640
FIT_SCENE = object()
_BALL_LABELS = {"ball", "sports ball", "soccer ball", "football", "basketball", "tennis ball",
                "baseball", "volleyball", "puck", "hockey puck"}
_PERSON_LABELS = {"person", "player", "athlete", "fighter"}
_MODEL_LOCK = threading.Lock()


@dataclass(frozen=True)
class Ball:
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class Athlete:
    left: float
    right: float
    height: float
    confidence: float


@dataclass(frozen=True)
class SportsSample:
    balls: list[Ball]
    athletes: list[Athlete]


def _installed_model():
    path = os.getenv("SPORTS_MODEL_PATH") or os.getenv("YOLO_MODEL_PATH") or "yolov8n.pt"
    weights = Path(path).expanduser().absolute()
    if not weights.is_file():
        return None
    with _MODEL_LOCK:
        return _load_model(weights)


def ball_detector():
    """Return a ball-only predictor for an installed model."""
    loaded = _installed_model()
    if loaded and loaded[1]:
        model, balls, _ = loaded
        return partial(_predict_balls, model, balls)
    return None


@lru_cache(maxsize=1)
def _load_model(weights):
    try:
        from ultralytics import YOLO

        model = YOLO(str(weights))
        names = model.names.items() if isinstance(model.names, dict) else enumerate(model.names)
        labels = {index: label.strip().lower().replace("_", " ") for index, label in names}
    except Exception as exc:
        log.warning("Sports detector unavailable, using visual framing (%s)", type(exc).__name__)
        return None
    return (model, [index for index, label in labels.items() if label in _BALL_LABELS],
            [index for index, label in labels.items() if label in _PERSON_LABELS])


def _predict_balls(model, classes, frame):
    with _MODEL_LOCK:
        results = model(frame, classes=classes, conf=MIN_CONFIDENCE,
                        max_det=4, verbose=False, save=False)
    found = []
    for result in results:
        for box in result.boxes:
            left, top, right, bottom = map(float, box.xyxy[0])
            height, width = frame.shape[:2]
            x, y = (left + right) / (2 * width), (top + bottom) / (2 * height)
            confidence = float(box.conf[0])
            if (0 <= x <= 1 and 0 <= y <= 1 and right > left and bottom > top
                    and MIN_CONFIDENCE <= confidence <= 1):
                found.append(Ball(x, y, confidence))
    return found


def _predict_scene(model, ball_classes, athlete_classes, frame):
    with _MODEL_LOCK:
        results = model(frame, classes=ball_classes + athlete_classes, conf=MIN_CONFIDENCE,
                        max_det=20, verbose=False, save=False)
    height, width = frame.shape[:2]
    balls, athletes = [], []
    for result in results:
        for box in result.boxes:
            left, top, right, bottom = map(float, box.xyxy[0])
            confidence, kind = float(box.conf[0]), int(box.cls[0])
            if not (0 <= left < right <= width and 0 <= top < bottom <= height
                    and MIN_CONFIDENCE <= confidence <= 1):
                continue
            if kind in ball_classes:
                balls.append(Ball((left + right) / (2 * width), (top + bottom) / (2 * height), confidence))
            elif kind in athlete_classes:
                athletes.append(Athlete(left / width, right / width, (bottom - top) / height, confidence))
    return SportsSample(balls, athletes)


def sample_detections(video_path, indices):
    """Read one color frame at a time and return scene tracking observations."""
    model = _installed_model()
    if not model or not (model[1] or model[2]):
        return ()

    import cv2
    from frame_sampler import read_at

    cap = cv2.VideoCapture(video_path)
    try:
        observations = []
        for index, frame in zip(indices, read_at(cap, indices)):
            detections = SportsSample([], [])
            if frame is not None:
                height, width = frame.shape[:2]
                if width > MAX_INPUT_WIDTH:
                    frame = cv2.resize(frame, (MAX_INPUT_WIDTH, round(height * MAX_INPUT_WIDTH / width)),
                                       interpolation=cv2.INTER_AREA)
                detections = _predict_scene(*model, frame)
            observations.append((index, detections))
        return observations
    except Exception as exc:
        log.warning("Sports inference failed, using visual framing (%s)", type(exc).__name__)
        return ()
    finally:
        cap.release()


def _distance(first, second):
    return math.hypot(first.x - second.x, first.y - second.y)


def _nearby(first, second, seconds):
    return seconds <= MAX_GAP_SECONDS and _distance(first, second) <= 0.08 + 0.85 * seconds


def _observations(samples, fps):
    """Start with two agreeing observations, then prefer a continuous path."""
    hits = [(index, balls) for index, balls in samples if balls]
    track = []
    for i, (index, balls) in enumerate(hits):
        if not track:
            if i == len(hits) - 1:
                break
            next_index, next_balls = hits[i + 1]
            seconds = (next_index - index) / fps
            candidates = [ball for ball in balls
                          if any(_nearby(ball, other, seconds) for other in next_balls)]
            chosen = max(candidates, key=lambda ball: ball.confidence, default=None)
        else:
            last_index, last_ball = track[-1]
            seconds = (index - last_index) / fps
            if seconds > MAX_GAP_SECONDS:
                break
            candidates = [ball for ball in balls if _nearby(last_ball, ball, seconds)]
            chosen = max(candidates, key=lambda ball: ball.confidence - _distance(ball, last_ball),
                         default=None)
        if chosen is not None:
            track.append((index, chosen))
    return track


def _athlete_pairs(samples):
    pairs, crowded = [], 0
    for index, sample in samples:
        if not isinstance(sample, SportsSample):
            continue
        people = sorted((p for p in sample.athletes if p.height >= 0.18 and p.confidence >= 0.5),
                        key=lambda p: p.height, reverse=True)
        if len(people) < 2:
            continue
        if len(people) >= 3 and people[2].height >= people[1].height * 0.8:
            crowded += 1
            continue
        first, second = people[:2]
        if second.height >= first.height * 0.45:
            pairs.append((index, min(first.left, second.left), max(first.right, second.right)))
    return pairs, crowded


def _covers_track(indices, frame_count, fps):
    return (indices[0] / fps <= MAX_GAP_SECONDS
            and (frame_count - 1 - indices[-1]) / fps <= MAX_GAP_SECONDS
            and all((b - a) / fps <= MAX_GAP_SECONDS for a, b in zip(indices, indices[1:])))


def _pan_toward(targets, crop_width, fps):
    current = targets[0]
    step = 1.25 * crop_width / fps
    dead_zone = 0.06 * crop_width
    positions = []
    for target in targets:
        delta = target - current
        if abs(delta) > dead_zone:
            current += min(step, max(-step, delta))
        positions.append(int(current) // 2 * 2)
    return positions


def scene_crop(samples, frame_count, source_width, crop_width, fps):
    """Follow visible sports subjects, or fit when a crop would cut them off."""
    import numpy as np

    if source_width <= crop_width:
        return [0] * frame_count
    ball_samples = [(i, sample.balls if isinstance(sample, SportsSample) else sample) for i, sample in samples]
    track = _observations(ball_samples, fps)
    enough = max(2, math.ceil(len(samples) / 2))
    ball_positions = None
    max_x = source_width - crop_width
    frame_indices = np.arange(frame_count)
    if len(track) >= enough:
        indices, balls = zip(*track)
        if _covers_track(indices, frame_count, fps):
            centers = [ball.x * source_width for ball in balls]
            ball_positions = np.interp(frame_indices, indices, centers)

    pairs, crowded = _athlete_pairs(samples)
    if len(pairs) >= enough:
        indices, left, right = zip(*pairs)
        if not _covers_track(indices, frame_count, fps):
            return FIT_SCENE
        lower = np.interp(frame_indices, indices, left) * source_width
        upper = np.interp(frame_indices, indices, right) * source_width
        if ball_positions is not None:
            lower = np.minimum(lower, ball_positions)
            upper = np.maximum(upper, ball_positions)
        targets = np.clip((lower + upper - crop_width) / 2, 0, max_x)
        positions = _pan_toward(targets, crop_width, fps)
        if np.all(lower >= positions) and np.all(upper <= np.asarray(positions) + crop_width):
            return positions
        return FIT_SCENE

    if ball_positions is None:
        return FIT_SCENE if len(pairs) + crowded >= enough else None
    positions = _pan_toward(np.clip(ball_positions - crop_width / 2, 0, max_x), crop_width, fps)
    visible = sum(positions[index] <= center <= positions[index] + crop_width
                  for index, center in zip(indices, centers))
    return positions if visible == len(track) else None
