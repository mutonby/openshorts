"""Conservative speaker suggestions from a steady, two-person clip."""

import math

import active_speaker
import split_layout


MAX_SECONDS = 75.0
MIN_SECONDS = 3.0
_SAMPLE_FPS = 10  # Four equally spaced samples in each 400 ms decision window.
_SIDES = ("left", "right")


def steady_pair(samples, width):
    """Use the framing detector's boxes only when both faces stay in place."""
    if not samples or width <= 0:
        return None
    faces = [[face for face in split_layout.dedupe_faces(sample)
              if face['box'][2] >= split_layout.MIN_FACE_WIDTH * width] for sample in samples]
    faces = [sample if len(sample) == 2 else [] for sample in faces]
    pair = split_layout.analyze_scene(faces, width)
    if pair is None:
        return None

    stable = 0
    for sample in faces:
        if not sample:
            continue
        boxes = sorted((item['box'] for item in sample), key=lambda box: box[0])
        if all(abs(x + w / 2 - cx) <= fw * .35 and abs(y + h / 2 - cy) <= fh * .35
               and .65 * fw <= w <= 1.55 * fw
               for (x, y, w, h), (cx, cy, fw, fh) in zip(boxes, pair)):
            stable += 1
    return pair if stable >= math.ceil(len(samples) * .80) else None


def confident_windows(activity, loudness):
    """Leave quiet, ambiguous and isolated windows without a speaker."""
    size = min(len(activity), len(loudness))
    if not size:
        return []
    activity = activity[:size]
    normalized = active_speaker.normalise_activity(activity)
    verdicts = active_speaker.attribute_windows(normalized, loudness[:size], min_margin=.50)
    clear = [winner if winner is not None and raw[winner] >= .75 and adjusted[winner] >= .35 else None
             for winner, raw, adjusted in zip(verdicts, activity, normalized)]
    return [winner if winner is not None and winner in (clear[i - 1] if i else None,
                                                        clear[i + 1] if i + 1 < size else None) else None
            for i, winner in enumerate(clear)]


def cue_suggestions(windows, cues):
    """Assign a cue only when one visible speaker has clear timing evidence."""
    if not all(side in windows for side in range(len(_SIDES))):
        return []
    width = active_speaker.WINDOW_SECONDS
    result = []
    for index, cue in enumerate(cues):
        start, end = cue['startMs'] / 1000, cue['endMs'] / 1000
        overlap = [0.0, 0.0]
        for slot in range(int(start / width), min(len(windows), math.ceil(end / width))):
            if (side := windows[slot]) is not None:
                overlap[side] += max(0.0, min(end, (slot + 1) * width) - max(start, slot * width))
        winner = int(overlap[1] > overlap[0])
        if overlap[winner] >= .70 * (end - start) and overlap[1 - winner] <= .10 * (end - start):
            result.append({'index': index, 'side': _SIDES[winner]})
    return result


def analyze(video_path, duration, cues):
    import cv2
    import frame_sampler
    from main import detect_face_candidates

    cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        if not math.isfinite(fps) or fps <= 0 or width <= 0:
            return [], "The clip picture could not be read."
        count = min(20, max(8, math.ceil(duration / 2)))
        slots = [int(fps * duration * (i + .5) / count) for i in range(count)]
        samples = [detect_face_candidates(frame) if frame is not None else []
                   for frame in frame_sampler.read_at(cap, slots)]
    except cv2.error as exc:
        raise RuntimeError("Could not decode the clip for speaker suggestions.") from exc
    finally:
        cap.release()
    pair = steady_pair(samples, width)
    if pair is None:
        return [], "Speaker suggestions need two people visible side by side in a steady shot."
    loudness = active_speaker.audio_envelope(video_path, 0, duration, timeout=15)
    if not any(loudness):
        return [], "Speaker suggestions need a readable audio track."
    activity = active_speaker.decode_activity(video_path, 0, duration,
        [split_layout.as_box(centre) for centre in pair], fps, sample_fps=_SAMPLE_FPS, timeout=40)
    suggestions = cue_suggestions(confident_windows(activity, loudness), cues)
    return suggestions, "" if suggestions else "The video did not give a clear match for these captions."
