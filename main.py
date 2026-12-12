import os
# OpenCV sizes its video decoder to every core, and a seek + read then decodes
# as many frames past the one asked as it has threads, on top of the pool's own
# overhead: the layout checks' samples cost twice the CPU for the same frames
# (benched 23-nov-2026: 55 CPU-s against 27 at four threads, 7 s against 8 on
# the clock). Read when cv2 opens a file, so it is set before the import.
os.environ.setdefault("OPENCV_FFMPEG_THREADS", "4")
import time
import cv2
import subprocess
import signal
import shutil
import argparse
import hashlib
import ai_cache
import re
import sys
import contextlib
import threading
from functools import partial
import unicodedata
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import numpy as np
from tqdm import tqdm
import yt_dlp
# import whisper (replaced by faster_whisper inside function)
from google import genai
from google.genai import types as genai_types

import clean_twin
from download_progress import DownloadProgress, twitch_hls_options
import frame_sampler
import framing
import export_quality
import candidate_review
import review_transcript
import content_types
import moment_search
import gpu_decode
import gemini_worker
import hook_grounding
import layout_picker
import llm_backend
import llm_route
import yt_account
import sponsor_segments
import twitch_signals
from clip_selection import (build_transcript_windows,
                            clip_duration_bounds, dedupe_overlapping,
                            detail_plan, vision_targets,
                            score_batches, shortlist_target,
                            snap_clip_to_words, trim_to_best,
                            vision_segments)
from ffmpeg_utils import (video_encode_args, cut_clip, QUALITY,
                          QUALITY_FAST, METADATA_SCRUB)
from dotenv import load_dotenv
import json
from jsonfile import write_json_atomic

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='google.protobuf')

# Load environment variables
load_dotenv()

# --- Constants ---
ASPECT_RATIO = 9 / 16

GEMINI_PROMPT_TEMPLATE = """
You are a senior short-form video editor. Read the ENTIRE transcript and word-level timestamps to choose the 3–15 MOST VIRAL moments for TikTok/IG Reels/YouTube Shorts. Each clip must be between 15 and 60 seconds long.

⚠️ FFMPEG TIME CONTRACT — STRICT REQUIREMENTS:
- Return timestamps in ABSOLUTE SECONDS from the start of the video (usable in: ffmpeg -ss <start> -to <end> -i <input> ...).
- Only NUMBERS with decimal point, up to 3 decimals (examples: 0, 1.250, 17.350).
- Ensure 0 ≤ start < end ≤ VIDEO_DURATION_SECONDS.
- Each clip between 15 and 60 s (inclusive).
- Prefer starting 0.2–0.4 s BEFORE the hook and ending 0.2–0.4 s AFTER the payoff.
- Use silence moments for natural cuts; never cut in the middle of a word or phrase.
- STRICTLY FORBIDDEN to use time formats other than absolute seconds.

VIDEO_DURATION_SECONDS: {video_duration}

TRANSCRIPT_TEXT (raw):
{transcript_text}

WORDS_JSON (array of {{w, s, e}} where s/e are seconds):
{words_json}

STRICT EXCLUSIONS:
- No generic intros/outros or purely sponsorship segments unless they contain the hook.
- No clips < 15 s or > 60 s.

OUTPUT — RETURN ONLY VALID JSON (no markdown, no comments). Order clips by predicted performance (best to worst). In the descriptions, ALWAYS include a CTA like "Follow me and comment X and I'll send you the workflow" (especially if discussing an n8n workflow):
{{
  "shorts": [
    {{
      "start": <number in seconds, e.g., 12.340>,
      "end": <number in seconds, e.g., 37.900>,
      "video_description_for_tiktok": "<description for TikTok oriented to get views>",
      "video_description_for_instagram": "<description for Instagram oriented to get views>",
      "video_title_for_youtube_short": "<title for YouTube Short oriented to get views 100 chars max>",
      "viral_hook_text": "<SHORT punchy text overlay (max 10 words) with 1-2 fitting emojis. MUST BE IN THE SAME LANGUAGE AS THE VIDEO TRANSCRIPT. Examples: 'POV: You realized... 😳', 'Did you know? 🤯', 'Stop doing this! 🚫'>"
    }}
  ]
}}
"""

# Consecutive detections a large target move must survive before the camera
# follows it (see SmoothedCameraman.update_target). Env-overridable so the
# damping can be dialled back without a deploy; 1 restores the old behaviour.
JUMP_CONFIRM_FRAMES = max(int(os.environ.get("JUMP_CONFIRM_FRAMES", "3")), 1)

# Reset the tracker and the cameraman's damping at every scene cut, so the
# first face found in the new shot is framed instantly instead of being treated
# as a suspicious "jump" from the previous shot's subject (see
# SmoothedCameraman.begin_scene). 0 restores the old behaviour.
SCENE_CUT_RESET = os.environ.get("SCENE_CUT_RESET", "1") != "0"


class SmoothedCameraman:
    """
    Handles smooth camera movement.
    Simplified Logic: "Heavy Tripod"
    Only moves if the subject leaves the center safe zone.
    Moves slowly and linearly.
    """
    def __init__(self, output_width, output_height, video_width, video_height, aspect_ratio=ASPECT_RATIO):
        self.output_width = output_width
        self.output_height = output_height
        self.video_width = video_width
        self.video_height = video_height
        self.aspect_ratio = aspect_ratio

        # Initial State
        self.current_center_x = video_width / 2
        self.target_center_x = video_width / 2

        # Calculate crop dimensions once
        self.crop_height = video_height
        self.crop_width = int(self.crop_height * aspect_ratio)
        if self.crop_width > video_width:
             self.crop_width = video_width
             self.crop_height = int(self.crop_width / aspect_ratio)
             
        # Safe Zone: 20% of the video width
        # As long as the target is within this zone relative to current center, DO NOT MOVE.
        self.safe_zone_radius = self.crop_width * 0.25

        # A target that teleports further than the safe zone in one detection is
        # far more often a detector error — a second face, a false positive, a
        # box snapping to a different body part — than a person who actually
        # moved that far. Committing to it immediately is what made the camera
        # swing: measured on real user footage, 22% of target updates jumped
        # more than the entire safe zone. So a big move has to REPEAT this many
        # times before the camera follows it; a wrong reading disappears on the
        # next detection and never moves the frame.
        #
        # The cost is latency on a genuinely fast move: at DETECT_STRIDE=4 and
        # 30fps, three confirmations is ~0.4s. That reads as an operator being
        # unhurried, which is the look we want, and it is far cheaper than the
        # whip-panning it replaces.
        #
        # Measured over 262s of TRACK footage from two real user videos
        # (26-jul-2026), confirm=1 -> 3: in-scene reversals 0.41/s -> 0.13/s
        # (-69%), camera travel 91px/s -> 60px/s (-34%). Per scene, 54 of 84 get
        # calmer and 23 are unchanged — but 7 get BUSIER, up to 59 -> 108px/s,
        # because committing later can leave the camera further to travel. Net
        # strongly positive, not universally so.
        self.jump_confirm_frames = JUMP_CONFIRM_FRAMES
        self._pending_target = None
        self._pending_count = 0
        self._snap_pending = False

    def begin_scene(self):
        """Forget the previous shot's subject at a scene cut.

        The jump damping above exists to reject detector noise INSIDE a shot.
        Across a cut it does the opposite of what is wanted: the new shot's face
        is (by construction) far from the old target, so it was held back for
        JUMP_CONFIRM_FRAMES detections and the camera then panned towards it at
        pan speed. On a real two-camera podcast (24-aug-2026) that showed up as
        a headless torso for 1.5s after every cut while the frame slid over to
        the speaker. The snap at the scene's first frame did not help: the
        target it snapped to was still the previous shot's.

        So: drop any pending jump, and cut (rather than pan) to the first target
        accepted in the new shot.
        """
        self._pending_target = None
        self._pending_count = 0
        self._snap_pending = True

    def update_target(self, face_box):
        """Update the target centre from a detection, ignoring lone big jumps."""
        if not face_box:
            return
        x, y, w, h = face_box
        new_center = x + w / 2

        if self._snap_pending:
            self._snap_pending = False
            self._pending_target = None
            self._pending_count = 0
            self.target_center_x = new_center
            self.current_center_x = new_center
            return

        if abs(new_center - self.target_center_x) > self.safe_zone_radius:
            # Same big move as last time? Count it. Otherwise start counting
            # afresh — two contradictory outliers must not confirm each other.
            if (self._pending_target is not None
                    and abs(new_center - self._pending_target) <= self.safe_zone_radius):
                self._pending_count += 1
            else:
                self._pending_target = new_center
                self._pending_count = 1
            if self._pending_count < self.jump_confirm_frames:
                return  # not convinced yet — hold the frame

        self._pending_target = None
        self._pending_count = 0
        self.target_center_x = new_center
    
    def get_crop_box(self, force_snap=False):
        """
        Returns the (x1, y1, x2, y2) for the current frame.
        """
        if force_snap:
            self.current_center_x = self.target_center_x
        else:
            diff = self.target_center_x - self.current_center_x
            
            # SIMPLIFIED LOGIC:
            # 1. Is the target outside the safe zone?
            if abs(diff) > self.safe_zone_radius:
                # 2. If yes, move towards it slowly (Linear Speed)
                # Determine direction
                direction = 1 if diff > 0 else -1
                
                # Speed: 2 pixels per frame (Slow pan)
                # If the distance is HUGE (scene change or fast movement), speed up slightly
                if abs(diff) > self.crop_width * 0.5:
                    speed = 15.0 # Fast re-frame
                else:
                    speed = 3.0  # Slow, steady pan
                
                self.current_center_x += direction * speed
                
                # Check if we overshot (prevent oscillation)
                new_diff = self.target_center_x - self.current_center_x
                if (direction == 1 and new_diff < 0) or (direction == -1 and new_diff > 0):
                    self.current_center_x = self.target_center_x
            
            # If inside safe zone, DO NOTHING (Stationary Camera)
                
        # Clamp center
        half_crop = self.crop_width / 2
        
        if self.current_center_x - half_crop < 0:
            self.current_center_x = half_crop
        if self.current_center_x + half_crop > self.video_width:
            self.current_center_x = self.video_width - half_crop
            
        x1 = int(self.current_center_x - half_crop)
        x2 = int(self.current_center_x + half_crop)
        
        x1 = max(0, x1)
        x2 = min(self.video_width, x2)
        
        y1 = 0
        y2 = self.video_height
        
        return x1, y1, x2, y2

class SpeakerTracker:
    """
    Tracks speakers over time to prevent rapid switching and handle temporary obstructions.
    """
    def __init__(self, stabilization_frames=15, cooldown_frames=30):
        self.active_speaker_id = None
        self.speaker_scores = {}  # {id: score}
        self.last_seen = {}       # {id: frame_number}
        self.locked_counter = 0   # How long we've been locked on current speaker
        
        # Hyperparameters
        self.stabilization_threshold = stabilization_frames # Frames needed to confirm a new speaker
        self.switch_cooldown = cooldown_frames              # Minimum frames before switching again
        self.last_switch_frame = -1000
        
        # ID tracking
        self.next_id = 0
        self.known_faces = [] # [{'id': 0, 'center': x, 'last_frame': 123}]

    def reset(self):
        """Forget every speaker at a scene cut.

        Identity, hysteresis and the switch cooldown are all about continuity
        within a shot. After a cut none of it applies: the sticky x3 bonus and
        the cooldown were holding the previous shot's speaker (returning None)
        for up to 30 frames while a new face sat unframed.
        """
        self.active_speaker_id = None
        self.speaker_scores = {}
        self.last_seen = {}
        self.locked_counter = 0
        self.last_switch_frame = -1000
        self.known_faces = []

    def get_target(self, face_candidates, frame_number, width):
        """
        Decides which face to focus on.
        face_candidates: list of {'box': [x,y,w,h], 'score': float}
        """
        current_candidates = []
        
        # 1. Match faces to known IDs (simple distance tracking)
        for face in face_candidates:
            x, y, w, h = face['box']
            center_x = x + w / 2
            
            best_match_id = -1
            min_dist = width * 0.15 # Reduced matching radius to avoid jumping in groups
            
            # Try to match with known faces seen recently
            for kf in self.known_faces:
                if frame_number - kf['last_frame'] > 30: # Forgot faces older than 1s (was 2s)
                    continue
                    
                dist = abs(center_x - kf['center'])
                if dist < min_dist:
                    min_dist = dist
                    best_match_id = kf['id']
            
            # If no match, assign new ID
            if best_match_id == -1:
                best_match_id = self.next_id
                self.next_id += 1
            
            # Update known face
            self.known_faces = [kf for kf in self.known_faces if kf['id'] != best_match_id]
            self.known_faces.append({'id': best_match_id, 'center': center_x, 'last_frame': frame_number})
            
            current_candidates.append({
                'id': best_match_id,
                'box': face['box'],
                'score': face['score']
            })

        # 2. Update Scores with decay
        for pid in list(self.speaker_scores.keys()):
             self.speaker_scores[pid] *= 0.85 # Faster decay (was 0.9)
             if self.speaker_scores[pid] < 0.1:
                 del self.speaker_scores[pid]

        # Add new scores
        for cand in current_candidates:
            pid = cand['id']
            # Score is purely based on size (proximity) now that we don't have mouth
            raw_score = cand['score'] / (width * width * 0.05)
            self.speaker_scores[pid] = self.speaker_scores.get(pid, 0) + raw_score

        # 3. Determine Best Speaker
        if not current_candidates:
            # If no one found, maintain last active speaker if cooldown allows
            # to avoid black screen or jump to 0,0
            return None 
            
        best_candidate = None
        max_score = -1
        
        for cand in current_candidates:
            pid = cand['id']
            total_score = self.speaker_scores.get(pid, 0)
            
            # Hysteresis: HUGE Bonus for current active speaker
            if pid == self.active_speaker_id:
                total_score *= 3.0 # Sticky factor
                
            if total_score > max_score:
                max_score = total_score
                best_candidate = cand

        # 4. Decide Switch
        if best_candidate:
            target_id = best_candidate['id']
            
            if target_id == self.active_speaker_id:
                self.locked_counter += 1
                return best_candidate['box']
            
            # New person. The cooldown must hold whether or not the current
            # speaker happens to be detected in THIS frame.
            #
            # It used to fall through and switch when the active speaker was
            # missing from the candidate list — a blink, a head turn or one
            # motion-blurred frame was enough. That is precisely when the
            # cooldown is needed, so it only ever fired when it wasn't: 3 of 7
            # target switches measured on a 12s clip (25-jul-2026) jumped the
            # cooldown this way, and every jump drags the camera across frame.
            #
            # Returning None holds instead: the caller only calls
            # update_target() on a truthy box, so the camera keeps its current
            # target and finishes whatever move it was making. The hold is
            # bounded by the cooldown itself — once it expires, a speaker who
            # really did leave the shot is switched away from normally.
            if frame_number - self.last_switch_frame < self.switch_cooldown:
                old_cand = next((c for c in current_candidates if c['id'] == self.active_speaker_id), None)
                return old_cand['box'] if old_cand else None

            self.active_speaker_id = target_id
            self.last_switch_frame = frame_number
            self.locked_counter = 0
            return best_candidate['box']
            
        return None

# Detectors never need full-resolution frames: MediaPipe returns relative
# coords and YOLO boxes are scaled back up. Running them on a ≤640px copy cuts
# per-frame preprocessing cost hard, which is what dominates CPU-only renders.
DETECT_MAX_WIDTH = 640
# Loaded on first use, never at import (the API and the tests import main
# without the ML stack). Each render thread gets its own MediaPipe detector
# (_mp_local), so parallel clips never queue on one graph; construction alone
# is serialised (_MP_INIT_LOCK: TFLite graph init is not thread-safe). YOLO
# has its own lock, so it never blocks MediaPipe.
DETECT_LOCK = threading.Lock()
_YOLO_LOCK = threading.Lock()
_MP_INIT_LOCK = threading.Lock()
_mp_local = threading.local()
_person_detector = None
_yolo_device_ready = False
# Detect every Nth frame; SmoothedCameraman interpolates between updates.
DETECT_STRIDE = max(int(os.environ.get("DETECT_STRIDE", "4")), 1)
# YOLO fallback (no face found) is far heavier than MediaPipe — extra throttle.
YOLO_FALLBACK_STRIDE = DETECT_STRIDE * 2


def _get_face_detector():
    """This thread's MediaPipe FaceDetection, made on its first use."""
    det = getattr(_mp_local, "face_detection", None)
    if det is None:
        with _MP_INIT_LOCK:
            from mediapipe import solutions
            det = solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.5)
        _mp_local.face_detection = det
    return det


def _person_model():
    """The YOLO person model, loaded on first use (YOLO_MODEL_PATH lets a
    deployment point at pre-downloaded weights) and moved to the GPU once
    when there is one (YOLO_GPU=0 keeps it on the CPU). Call under _YOLO_LOCK."""
    global _person_detector, _yolo_device_ready
    if _person_detector is None:
        from ultralytics import YOLO
        _person_detector = YOLO(os.environ.get("YOLO_MODEL_PATH", "yolov8n.pt"))
    if not _yolo_device_ready:
        _yolo_device_ready = True
        if _gpu_for_yolo():
            try:
                _person_detector.to("cuda")
            except Exception as e:  # noqa: BLE001 - the CPU still works
                print(f"⚠️ YOLO stays on the CPU: {type(e).__name__}: {e}")
    return _person_detector


def _gpu_for_yolo():
    """A CUDA device YOLO may use (YOLO_GPU=0 says no)."""
    if os.environ.get("YOLO_GPU", "1").strip() == "0":
        return False
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception as e:  # noqa: BLE001 - no torch / no driver: the CPU
        print(f"⚠️ No GPU for YOLO ({type(e).__name__}: {e}); it runs on the CPU.")
        return False


def warm_person_detector():
    """Load YOLO onto the GPU before parallel clip workers start, so they do
    not all wait on the first load. Nothing without a GPU: there the model
    is only a fallback, loaded when a clip needs it."""
    if not _gpu_for_yolo():
        return
    with _YOLO_LOCK:
        _person_model()


def _yolo_predict(images):
    """YOLO person boxes (class 0) for one frame or a list of frames, under
    _YOLO_LOCK; half precision on a GPU."""
    with _YOLO_LOCK:
        model = _person_model()
        if str(getattr(model, "device", "")).startswith("cuda"):
            return model(images, verbose=False, classes=[0], half=True)
        return model(images, verbose=False, classes=[0])


def _detection_frame(frame):
    """Downscaled copy for detectors. Returns (small_frame, scale) with
    scale mapping small-frame pixel coords back to the original frame."""
    h, w = frame.shape[:2]
    if w <= DETECT_MAX_WIDTH:
        return frame, 1.0
    scale = w / DETECT_MAX_WIDTH
    small = cv2.resize(frame, (DETECT_MAX_WIDTH, max(int(h / scale), 2)),
                       interpolation=cv2.INTER_AREA)
    return small, scale


def _face_boxes(results, width, height):
    """MediaPipe detections as [{'box': [x, y, w, h], 'score': area}] in a
    ``width`` x ``height`` frame (its coordinates are relative, so the
    mapping back from a downscaled copy is exact)."""
    if not results.detections:
        return []
    candidates = []
    for detection in results.detections:
        bbox = detection.location_data.relative_bounding_box
        x = int(bbox.xmin * width)
        y = int(bbox.ymin * height)
        w = int(bbox.width * width)
        h = int(bbox.height * height)
        candidates.append({'box': [x, y, w, h], 'score': w * h})
    return candidates


def detect_face_candidates_rgb(rgb_frame):
    """Face detection on an already-downscaled RGB24 frame (skips cvtColor + resize)."""
    height, width, _ = rgb_frame.shape
    if not rgb_frame.flags.c_contiguous:
        rgb_frame = np.ascontiguousarray(rgb_frame)
    return _face_boxes(_get_face_detector().process(rgb_frame), width, height)


def detect_face_candidates(frame, full_resolution=False):
    """
    Returns list of all detected faces using lightweight FaceDetection.
    Boxes are in ORIGINAL frame coordinates (detection runs downscaled;
    MediaPipe's relative coords make the mapping exact).
    """
    height, width, _ = frame.shape
    small = frame if full_resolution else _detection_frame(frame)[0]
    rgb_frame = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return _face_boxes(_get_face_detector().process(rgb_frame), width, height)


def _best_person_box(result, scale):
    best_box = None
    max_area = 0
    for box in result.boxes:
        x1, y1, x2, y2 = [int(i * scale) for i in box.xyxy[0]]
        w = x2 - x1
        h = y2 - y1
        area = w * h
        if area > max_area:
            max_area = area
            best_box = [x1, y1, w, int(h * 0.4)]
    return best_box


def detect_persons_yolo_batch(frames):
    """YOLO person detection over several BGR frames in ONE call (batched,
    half precision on a GPU)."""
    if not frames:
        return []
    prepped = []
    scales = []
    for f in frames:
        small, sc = _detection_frame(f)
        prepped.append(small if small.flags.c_contiguous else np.ascontiguousarray(small))
        scales.append(sc)
    results = _yolo_predict(prepped)
    return [_best_person_box(r, sc) for r, sc in zip(results, scales)]


def detect_person_yolo(frame):
    """
    Fallback: Detect largest person using YOLO when face detection fails.
    Returns [x, y, w, h] of the person's 'upper body' approximation, in
    ORIGINAL frame coordinates (inference runs on a downscaled copy).
    """
    small, scale = _detection_frame(frame)
    results = _yolo_predict(small)
    if not results:
        return None
    return _best_person_box(results[0], scale)

def create_general_frame(frame, output_width, output_height):
    """
    Creates a 'General Shot' frame: 
    - Background: Blurred zoom of original
    - Foreground: Original video scaled to fit width, centered vertically.
    """
    orig_h, orig_w = frame.shape[:2]
    
    # 1. Background (Fill Height)
    # Crop center to aspect ratio
    bg_scale = output_height / orig_h
    bg_w = int(orig_w * bg_scale)
    bg_resized = cv2.resize(frame, (bg_w, output_height), interpolation=cv2.INTER_LINEAR)

    # Crop center of background
    start_x = (bg_w - output_width) // 2
    if start_x < 0: start_x = 0
    background = bg_resized[:, start_x:start_x+output_width]
    if background.shape[1] != output_width:
        background = cv2.resize(background, (output_width, output_height), interpolation=cv2.INTER_LINEAR)

    # Blur background: blur at quarter resolution and scale back up — visually
    # identical for a defocused backdrop, an order of magnitude cheaper than a
    # 51px Gaussian at full size.
    small_bg = cv2.resize(background, (max(output_width // 4, 2), max(output_height // 4, 2)),
                          interpolation=cv2.INTER_AREA)
    small_bg = cv2.GaussianBlur(small_bg, (13, 13), 0)
    background = cv2.resize(small_bg, (output_width, output_height),
                            interpolation=cv2.INTER_LINEAR)

    # 2. Foreground (Fit Width)
    scale = output_width / orig_w
    fg_h = int(orig_h * scale)
    foreground = cv2.resize(frame, (output_width, fg_h), interpolation=cv2.INTER_LINEAR)

    # A source taller than the output fills the width at a height that does not
    # fit: centre-crop it instead of indexing the frame with a negative offset,
    # which raises rather than renders.
    if fg_h > output_height:
        top = (fg_h - output_height) // 2
        foreground = foreground[top:top + output_height, :]
        fg_h = output_height

    # 3. Overlay
    y_offset = (output_height - fg_h) // 2

    # Clone background to avoid modifying it
    final_frame = background.copy()
    final_frame[y_offset:y_offset+fg_h, :] = foreground
    
    return final_frame

# NOTE: a "route text-heavy scenes to GENERAL" rule was tried here and removed
# on 26-jul-2026. The problem it targets is real — a screencast that happens to
# contain one face gets cropped to the face and its headlines come out cut
# mid-word — but edge density is the wrong signal for it. Measured: a
# constructed talking-head-beside-a-chart scored 0.012 while the SAME shot
# without the panels scored 0.029, because a flat panel of text has far fewer
# edges than ordinary scene detail. Canny measures visual busyness, not text.
# A real fix needs an actual text detector (MSER/EAST) validated against clips
# that contain the failure mode; this corpus has almost none.


def analyze_scenes_strategy(video_path, scenes, analysis=None):
    """
    Analyzes each scene to determine if it should be TRACK (Single person) or GENERAL (Group/Wide).
    Returns list of strategies corresponding to scenes.
    """
    strategies = []
    if analysis is not None:
        fps = analysis.fps or 30.0
        counts_per_scene = [[] for _ in scenes]
        for si, (start, end) in enumerate(scenes):
            s_f, e_f = start.get_frames(), end.get_frames()
            margin = min(2, max(0, (e_f - s_f - 1) // 2))
            frames_to_check = sorted(set(
                int(round(f)) for f in np.linspace(s_f + margin, e_f - 1 - margin, 5)
            ))
            for f_idx in frames_to_check:
                frame = analysis.frame_at(f_idx)
                if frame is None or frame.mean() < 16:
                    continue
                candidates = analysis.faces_at(f_idx, orig_coords=False)
                counts_per_scene[si].append(len(candidates))
        for face_counts in counts_per_scene:
            avg_faces = sum(face_counts) / len(face_counts) if face_counts else 0
            strategies.append('GENERAL' if (avg_faces > 1.2 or avg_faces < 0.5) else 'TRACK')
        max_flip_frames = int(2.0 * fps)
        for i in range(1, len(strategies) - 1):
            dur = scenes[i][1].get_frames() - scenes[i][0].get_frames()
            if (dur < max_flip_frames
                    and strategies[i - 1] == strategies[i + 1] != strategies[i]):
                strategies[i] = strategies[i - 1]
        return strategies

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return ['TRACK'] * len(scenes)

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        # Every scene's samples first, then one forward pass over the clip
        # (frame_sampler): same frames, same detector calls in the same order.
        plan = []
        for si, (start, end) in enumerate(scenes):
            s_f, e_f = start.get_frames(), end.get_frames()
            # Sample 5 frames spread across the scene, clamped inside it (the old
            # start+5/end-5 samples landed outside scenes shorter than ~10 frames).
            margin = min(2, max(0, (e_f - s_f - 1) // 2))
            frames_to_check = sorted(set(
                int(round(f)) for f in np.linspace(s_f + margin, e_f - 1 - margin, 5)
            ))
            plan.extend((si, f_idx) for f_idx in frames_to_check)

        counts_per_scene = [[] for _ in scenes]
        frames = frame_sampler.read_at_path(video_path, cap, [f_idx for _si, f_idx in plan])
        for (si, _f_idx), frame in tqdm(zip(plan, frames), total=len(plan),
                                        desc="   Analyzing Scenes"):
            if frame is None:
                continue

            # Near-black frames (fades, cut-to-black) carry no faces and used
            # to drag single-person scenes into GENERAL. Skip them.
            if frame.mean() < 16:
                continue

            # Detect faces
            candidates = detect_face_candidates(frame)
            counts_per_scene[si].append(len(candidates))

        for face_counts in counts_per_scene:
            # Decision Logic
            if not face_counts:
                avg_faces = 0
            else:
                avg_faces = sum(face_counts) / len(face_counts)

            # Strategy:
            # 0 faces -> GENERAL (Landscape/B-roll)
            # 1 face -> TRACK
            # > 1.2 faces -> GENERAL (Group)

            if avg_faces > 1.2 or avg_faces < 0.5:
                strategies.append('GENERAL')
            else:
                strategies.append('TRACK')

    finally:
        cap.release()

    # Hysteresis: a short scene whose two neighbors agree on the opposite
    # strategy is almost always a sampling miss (profile face, insert shot).
    # Each TRACK<->GENERAL flip is a full on-screen layout change, so flapping
    # is worse than an occasional wrong-but-stable choice.
    max_flip_frames = int(2.0 * fps)
    for i in range(1, len(strategies) - 1):
        dur = scenes[i][1].get_frames() - scenes[i][0].get_frames()
        if (dur < max_flip_frames
                and strategies[i - 1] == strategies[i + 1] != strategies[i]):
            strategies[i] = strategies[i - 1]

    return strategies

def detect_scenes(video_path):
    import scene_detection
    return scene_detection.detect_scenes(video_path)

def get_video_resolution(video_path):
    probe = cv2.VideoCapture(video_path)
    try:
        if not probe.isOpened():
            raise IOError(f"cannot open video: {video_path}")
        return (int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        probe.release()


# Byte budget for the sanitized video title used as the stem of every derived
# file. Filesystems cap a name in BYTES (255 on ext4), not characters, and the
# pipeline decorates this stem: "_clip_10.mp4" (12), "subtitled_<ts>_" (21),
# "hooked_<ts>_" (18), "temp_hook_<hex8>_" (19), "autosubs_<ts>_" + ".ass" (24).
# Budgeting 120 bytes leaves room for all of them stacked (worst chain:
# subtitled_<ts>_hooked_<ts>_<stem>_clip_NN.mp4 ≈ 171 bytes) under the limit.
#
# The old cap was 100 CHARACTERS, which is 300 bytes of Bengali or Arabic — over
# the limit before any decoration. It surfaced as OSError 36 killing the hook
# endpoint in prod on 26-jul-2026.
MAX_TITLE_BYTES = 120


def truncate_bytes(text, max_bytes):
    """Trim ``text`` to a byte budget without splitting a multi-byte character."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", "ignore")


def sanitize_filename(filename):
    """Remove invalid characters from filename and bound it for the filesystem."""
    # "canción" has two Unicode spellings: a precomposed ó (NFC) or an o plus a
    # combining acute (NFD). yt-dlp hands over titles in either, and the name
    # becomes the clip file, the R2 key and the URL path. Measured 24-ago-2026:
    # a key carrying the combining form is fetchable by a <video> element but a
    # fetch() of the same URL comes back 503, which broke the download button on
    # every clip with a Spanish title. Normalising here fixes the whole chain at
    # its source, and is a no-op for the ASCII names that already worked.
    filename = unicodedata.normalize('NFC', filename)
    filename = re.sub(r'[<>:"/\\|?*#]', '', filename)
    filename = filename.replace(' ', '_')
    return truncate_bytes(filename, MAX_TITLE_BYTES)


def is_youtube_url(url):
    """True for the hosts the proxy chain exists for. Anything else (a CDN
    mp4, tmpfiles/catbox, an R2 link) has no IP ban to dodge and downloads
    5-10x faster from the server's own IP than through the ISP proxies."""
    try:
        from urllib.parse import urlparse
        host = (urlparse(url).hostname or "").lower().rstrip(".")
    except Exception:
        return False  # never the per-GB proxy for something we cannot even parse
    # The domain itself or a subdomain of it: a bare suffix match let
    # "evilyoutube.com" count as YouTube and download through the paid proxy.
    return any(host == domain or host.endswith("." + domain)
               for domain in ("youtube.com", "youtu.be", "youtube-nocookie.com", "googlevideo.com"))


# A ranged download is ffmpeg reading each stream in one long HTTP request
# (yt-dlp hands it the range). A connection dropped mid-stream ends the input
# with "Error during demuxing: Input/output error", ffmpeg still exits 0 and
# the attempt "succeeds" with the first minutes only: the file is measured
# against its range instead (``ranged_cut_short``). ffmpeg is NOT told to
# reconnect: a stream the site keeps ending comes back a few MB at a time, at
# a fraction of playback speed, and the fetch then holds the job, and the
# worker waiting for its source, for the best part of an hour.
#
# A ranged file this much shorter than the range it asked for was cut short.
RANGED_SHORTFALL_SECONDS = 90.0


class RangedDownloadCutShort(RuntimeError):
    """A ranged download ended well before its range: the stream dropped."""


def ranged_cut_short(got_seconds, want_seconds) -> bool:
    """True when a ranged download of ``want_seconds`` produced clearly less.
    Unknown lengths (None/0) are never called short."""
    try:
        got, want = float(got_seconds or 0), float(want_seconds or 0)
    except (TypeError, ValueError):
        return False
    return got > 0 and want > 0 and got + RANGED_SHORTFALL_SECONDS < want


def _media_seconds(path):
    """The container's duration in seconds via ffprobe, or None."""
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            stderr=subprocess.DEVNULL, timeout=60)
        return float(out.decode().strip() or 0) or None
    except Exception:
        return None


# How long a ranged fetch may last, and how slowly it may come in, before it
# is ended and the part that came in is kept. The site paces some of those
# long reads to a fraction of playback speed: a 20-minute range then takes
# the best part of an hour, and each such fetch holds a slot here and the
# worker waiting for its source, so the slow ones pile up until nothing else
# is prepared. 0 turns a limit off.
def _seconds_env(name, default):
    try:
        return max(0.0, float(os.environ.get(name, "").strip() or default))
    except ValueError:
        return float(default)


RANGED_FETCH_MAX_SECONDS = _seconds_env("RANGED_FETCH_MAX_SECONDS", 300.0)
RANGED_FETCH_MIN_KBPS = _seconds_env("RANGED_FETCH_MIN_KBPS", 100.0)
RANGED_FETCH_WINDOW_SECONDS = 60.0
RANGED_FETCH_GRACE_SECONDS = 90.0


_GUARD_BLIND_WARNED = False


def _own_ffmpeg_portable(marker):
    """``_own_ffmpeg`` where there is no ``/proc`` (macOS, Windows): through
    psutil. Without psutil the guard cannot see ffmpeg: said once, loudly."""
    global _GUARD_BLIND_WARNED
    try:
        import psutil
    except ImportError:
        if not _GUARD_BLIND_WARNED:
            _GUARD_BLIND_WARNED = True
            print("⚠️ Ranged fetch guard: no /proc and no psutil on this system, so a slow or "
                  "overlong ranged fetch cannot be stopped. Install psutil to enforce "
                  "RANGED_FETCH_MAX_SECONDS / RANGED_FETCH_MIN_KBPS.", flush=True)
        return []
    found = []
    try:
        children = psutil.Process(os.getpid()).children(recursive=True)
    except psutil.Error as e:
        print(f"⚠️ Ranged fetch guard: could not list this process's children ({type(e).__name__}: {e})")
        return found
    for child in children:
        try:
            argv = child.cmdline()
        except psutil.Error:
            continue                     # gone, or not ours to read
        if (argv and os.path.basename(argv[0]).lower().startswith("ffmpeg")
                and any(marker in a for a in argv)):
            found.append(child.pid)
    return found


def _own_ffmpeg(marker):
    """Pids of this process's ffmpeg children whose command line holds
    ``marker`` (the job's directory). Read from ``/proc`` on Linux, through
    psutil elsewhere (``_own_ffmpeg_portable``)."""
    found = []
    me = os.getpid()
    try:
        entries = os.listdir("/proc")
    except OSError:
        return _own_ffmpeg_portable(marker)
    for name in entries:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as f:
                stat = f.read().decode("utf-8", "replace")
            # "pid (comm) state ppid ...": comm may hold spaces and brackets.
            if int(stat.rsplit(")", 1)[1].split()[1]) != me:
                continue
            with open(f"/proc/{name}/cmdline", "rb") as f:
                argv = f.read().split(b"\0")
        except (OSError, ValueError, IndexError):
            continue
        if (argv and os.path.basename(argv[0]).startswith(b"ffmpeg")
                and any(marker.encode() in a for a in argv)):
            found.append(int(name))
    return found


class RangedFetchGuard:
    """Ends a ranged fetch that lasts too long or comes in too slowly.

    ffmpeg is interrupted, not killed: it closes the file it was writing, so
    the part that came in is a whole video, checked like one whose stream
    dropped. Fail-open: with nothing to measure or nobody to stop, the fetch
    runs as it always did."""

    def __init__(self, directory, max_seconds=None, min_kbps=None, clock=time.monotonic):
        self.directory = directory
        self.max_seconds = RANGED_FETCH_MAX_SECONDS if max_seconds is None else max_seconds
        self.min_kbps = RANGED_FETCH_MIN_KBPS if min_kbps is None else min_kbps
        self.clock = clock
        self.fired = None                # why it ended the fetch, once it did
        self._samples = []               # (seconds since the start, bytes on disk)
        self._done = threading.Event()
        self._thread = None

    def _size(self):
        total = 0
        try:
            for name in os.listdir(self.directory):
                if name.endswith(".part"):
                    total += os.path.getsize(os.path.join(self.directory, name))
        except OSError:
            pass
        return total

    def verdict(self, elapsed, size):
        """Why the fetch must end now, or None. ``size``: bytes on disk."""
        self._samples.append((elapsed, size))
        if self.max_seconds and elapsed >= self.max_seconds:
            return f"still fetching after {elapsed:.0f}s"
        if not self.min_kbps or elapsed < RANGED_FETCH_GRACE_SECONDS:
            return None
        # The oldest sample inside the window, against now.
        then = [x for x in self._samples if elapsed - x[0] <= RANGED_FETCH_WINDOW_SECONDS][0]
        span = elapsed - then[0]
        if span < RANGED_FETCH_WINDOW_SECONDS * 0.75:
            return None
        rate = (size - then[1]) / 1024.0 / span
        if rate < self.min_kbps:
            return f"coming in at {rate:.0f} KB/s"
        return None

    def _stop_ffmpeg(self):
        pids = _own_ffmpeg(self.directory)
        for pid in pids:
            try:
                # On Windows os.kill with SIGINT terminates the process: the
                # attempt then fails like one that ignored the interrupt.
                os.kill(pid, signal.SIGINT)
            except ProcessLookupError:
                pass                     # it ended on its own meanwhile
            except OSError as e:
                print(f"⚠️ Ranged fetch guard could not interrupt ffmpeg {pid} ({type(e).__name__}: {e})")
        return pids

    def _run(self):
        start = self.clock()
        while not self._done.wait(5.0):
            why = self.verdict(self.clock() - start, self._size())
            if why is None:
                continue
            if not self._stop_ffmpeg():
                continue                 # nobody to stop (yet): look again
            self.fired = why
            print(f"⏱️ Ranged fetch {why}: ending it and keeping what came in.", flush=True)
            # One that ignores the interrupt is killed: the attempt then fails
            # like any other and the next route is tried.
            if not self._done.wait(30.0):
                for pid in _own_ffmpeg(self.directory):
                    try:
                        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
                    except ProcessLookupError:
                        pass
                    except OSError as e:
                        print(f"⚠️ Ranged fetch guard could not kill ffmpeg {pid} ({type(e).__name__}: {e})")
            return

    def __enter__(self):
        if self.max_seconds or self.min_kbps:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._done.set()
        return False


def exit_refused(err) -> bool:
    """A proxy answered the CONNECT itself with a refusal (a provider that does
    not carry that site, an ACL): the site was never reached, so the failure
    says nothing about the video and another exit may open the tunnel."""
    e = str(err or "").lower()
    return "tunnel connection failed" in e


# What another exit IP can fix, and what it cannot (the video itself). The
# same lists as cloud/metering.py's probe (``static_failure_warrants_paid``),
# kept here because job processes do not import the Cloud package; a test
# (tests/test_fix_c_downloads.py) holds the two copies equal.
PAID_IP_HINTS = (
    "sign in to confirm you", "not a bot", "http error 403", "http error 429",
    "http error 407", "http error 502", "http error 503", "proxyerror",
    "tunnel connection failed", "connection reset", "timed out", "timeout",
    "unable to download webpage", "unable to download api page",
    "video unavailable",
    "remote end closed", "connection refused", "network is unreachable",
    "name or service not known", "eof occurred",
)
PAID_CONTENT_HINTS = (
    "private video", "has been removed", "members-only",
    "join this channel", "not available on this app", "is not a valid url",
    "unsupported url", "no video formats found", "premieres in", "will begin in",
    "this live event", "no duration in metadata", "requested format is not available",
    "account has been terminated", "video is age", "confirm your age", "age-restricted",
    "available in your country", "in your country", "geo-restricted", "geoblock",
    "blocked it in your country",
)


def static_failure_warrants_paid(err) -> bool:
    """Does this failure on a free route justify the per-GB proxy? Only one
    another IP can fix (CLAUDE.md); a removed or private video is not."""
    e = str(err or "").lower()
    if any(h in e for h in PAID_CONTENT_HINTS):
        return False
    return any(h in e for h in PAID_IP_HINTS)


def transient_connection(err) -> bool:
    """The connection never came up (no route for the address family the
    resolver picked, a reset, a name that did not resolve that second): the
    same request a moment later usually goes through."""
    e = str(err or "").lower()
    return any(k in e for k in (
        "network is unreachable", "failed to establish a new connection",
        "connection reset", "temporary failure in name resolution",
        "name or service not known", "remote end closed connection"))


def plan_download_attempts(direct_first, statics, paid, have_hd, youtube=True,
                           skip_statics=False):
    """Ordered (label, capped, proxy) download plan — pure, unit-tested.

    ``skip_statics`` (env ``DOWNLOAD_SKIP_STATICS=1``, set by app.py when the
    metering probe already saw every static IP bot-checked for this video and
    the paid proxy answer): go straight to the paid attempts. The verdict is
    per video and the same on every IP (30-sep-2026), so the free attempts
    would only add latency and more hits on IPs YouTube is scoring. Ignored
    without a paid proxy: the statics are then all there is.

    ``youtube=False`` (a direct file URL, another site): the server's own IP
    first, then the static proxies; the paid per-GB proxy is never used. The
    caller stops at the first static that reaches the site: the next one is
    only for an exit that refuses the tunnel (``exit_refused``).

    Cheapest bandwidth first: the server's own IP, then the flat-rate static
    ISP proxies (uncapped 1080p, free bytes), then the per-GB paid proxy
    (720p cost cap), and last the conservative fallback strategy through the
    paid proxy (or a static/direct when no paid proxy is configured).
    ``capped`` marks attempts whose bytes are billed per GB."""
    if not youtube:
        plan = [('direct', False, None)]
        for i, static in enumerate(statics):
            plan.append(('static-fallback' + (str(i + 1) if i else ''), False, static))
        return plan
    if skip_statics and paid:
        statics, direct_first = [], False
    plan = []
    if direct_first:
        plan.append(('HD-direct', False, None))
    if have_hd:
        for i, s in enumerate(statics):
            plan.append((f'HD-static{i + 1}', False, s))
    if statics and paid:
        # The conservative clients (tv_embed/android) through a FREE static,
        # before any per-GB attempt: YouTube serves a fake "Video unavailable"
        # to the web/HD client from datacenter-ISP ranges on some videos while
        # the fallback clients pass on the very same IPs (verified 4-sep-2026,
        # all three statics, three countries). Costs nothing and the paid path
        # was capped to 720p anyway, so there is no quality trade.
        plan.append(('fallback-static', False, statics[0]))
    if have_hd:
        plan.append(('HD', bool(paid), paid))
    plan.append(('fallback', bool(paid),
                 paid if paid else (statics[0] if statics else None)))
    return plan


def _file_stamp(path):
    try:
        st = os.stat(path)
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return None


def cap_source_duration(input_video, max_minutes, safety=False, start_seconds=0.0, exact=False):
    """Cut ``input_video`` down to its first ``max_minutes`` minutes, in place.

    With ``start_seconds`` (``SOURCE_START_SECONDS``: a stretch the user picked
    in the dashboard) the cut keeps ``max_minutes`` from that point instead.
    That cut is not idempotent, so a ``.range`` stamp next to the file records
    it, and a resumed job finding the same file already cut leaves it alone.

    Set through ``MAX_SOURCE_MINUTES`` by app.py when the user accepted the
    quota wall's "clip the first N minutes" offer: only N minutes were
    reserved, so nothing downstream may see more of the source than that.
    Cutting the file itself (rather than passing a window around) keeps every
    later stage byte-identical: transcription, the layout picker, the clip
    editor's re-renders and ``/api/source`` all read the same path. A source
    already within the cap is left untouched.

    Stream copy first (seconds, no quality loss; the cut lands on a packet
    boundary a fraction of a second past N). If the container refuses a copy
    the fallback re-encodes, which is slow but rare.

    ``exact=True`` re-encodes a cut from ``start_seconds`` instead of copying:
    a copy starts on the keyframe before the start, so the file's 0 is not
    exactly that source second. A light-source job (light_source.py) needs it
    exact: its full-quality windows are fetched at the file's times plus the
    start, and must match it frame for frame.

    ``safety=True`` is the whole-video case (``SOURCE_CAP_MINUTES``): the
    reservation covered the duration the metering probe saw, rounded up, and
    the cut only exists for a download that turns out clearly longer than
    that (a server answering the probe and the download differently). So it
    never cuts a file whose duration it cannot read, and it ignores anything
    within 30 s of the cap.
    """
    try:
        secs = float(max_minutes) * 60.0
    except (TypeError, ValueError):
        return input_video
    if secs <= 0:
        return input_video
    try:
        start = max(0.0, float(start_seconds or 0))
    except (TypeError, ValueError):
        start = 0.0
    range_stamp = f"{input_video}.range"
    if start > 0 or exact:
        try:
            with open(range_stamp) as f:
                if json.load(f) == _file_stamp(input_video):
                    return input_video
        except (OSError, ValueError):
            pass
    duration = 0.0
    try:
        cap = cv2.VideoCapture(input_video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        duration = (int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / fps) if fps else 0.0
        cap.release()
    except Exception as e:
        print(f"⚠️ Could not read the source duration before cutting it ({type(e).__name__}: {e})")
        duration = 0.0
    if not start and duration and duration <= secs + (30.0 if safety else 0.001 if exact else 1.0):
        return input_video
    # ffmpeg answers a seek past the end with an empty file (re-encode) or the
    # last keyframe's stretch (copy), which then replaced the source: an
    # upload was lost. The source stays as it is. Its end from ffprobe when
    # OpenCV could not read it.
    known_end = duration
    if start and not known_end:
        probed = _media_seconds(input_video)
        known_end = probed if probed and math.isfinite(probed) else 0.0
    if start and known_end and start >= known_end:
        raise RuntimeError(f"The chosen start ({start / 60:.1f} min) is past the end of the source "
                           f"({known_end / 60:.1f} min). Pick a part inside the video.")
    if safety and not duration:
        return input_video
    root, ext = os.path.splitext(input_video)
    tmp = f"{root}.capped{ext or '.mp4'}"
    encode = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-b:a", "160k"]
    if ext.lower() == ".webm":
        encode = ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "5",
                  "-crf", "23", "-b:v", "0", "-c:a", "libopus", "-b:a", "160k"]
    attempts = [encode] if exact else [["-c", "copy"], encode]
    for codec_args in attempts:
        seek = ["-ss", f"{start:.3f}"] if start else []
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *seek, "-i", input_video,
               "-t", f"{secs:.3f}", *codec_args, "-movflags", "+faststart", tmp]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=3600)
            # Never replace the source with a cut that holds nothing (a seek
            # past the end when the duration could not be read above).
            if shutil.which("ffprobe"):
                got = _media_seconds(tmp)
                if not got or not math.isfinite(got) or got <= 0:
                    raise RuntimeError(f"the cut from {start:.1f}s holds no video (past the end of the source?)")
            elif not os.path.exists(tmp) or os.path.getsize(tmp) < 4096:
                raise RuntimeError(f"the cut from {start:.1f}s is empty (past the end of the source?)")
            os.replace(tmp, input_video)
            shown = f"{int(math.ceil(duration / 60))}" if duration else "?"
            if start > 0 or exact:
                try:
                    with open(range_stamp, "w") as f:
                        json.dump(_file_stamp(input_video), f)
                except OSError as e:
                    # Without the stamp a resumed job would cut the cut again.
                    print(f"⚠️ Could not save the cut's range stamp ({type(e).__name__}: {e})")
            if start:
                print(f"✂️ Clipping {start / 60:.1f}-{(start + secs) / 60:.1f} min of {shown}: "
                      f"the part picked in the dashboard.")
            elif safety:
                print(f"✂️ The downloaded source runs {shown} min, longer than the "
                      f"{float(max_minutes):g} min measured and reserved at submit; "
                      f"clipping the first {float(max_minutes):g} min.")
            else:
                print(f"✂️ Clipping the first {float(max_minutes):g} min of {shown}: "
                      f"that is what the plan's remaining minutes cover.")
            return input_video
        except Exception as e:
            try:
                os.remove(tmp)
            except OSError:
                pass
            print(f"⚠️ Could not cut the source to {float(max_minutes):g} min "
                  f"({' '.join(codec_args[:2])}): {str(e)[:200]}")
    raise RuntimeError(f"could not cut the source to its first {float(max_minutes):g} minutes")


def cut_to_reserved(path, exact=False):
    """``path`` cut to what the job reserved: the picked stretch or first
    minutes (``MAX_SOURCE_MINUTES``/``SOURCE_START_SECONDS``), else the safety
    cap of a whole-video job (``SOURCE_CAP_MINUTES``)."""
    if os.environ.get("MAX_SOURCE_MINUTES", "").strip():
        return cap_source_duration(path, os.environ["MAX_SOURCE_MINUTES"],
                                   start_seconds=os.environ.get("SOURCE_START_SECONDS", 0),
                                   exact=exact)
    if os.environ.get("SOURCE_CAP_MINUTES", "").strip():
        return cap_source_duration(path, os.environ["SOURCE_CAP_MINUTES"], safety=True)
    return path


def reserved_offset() -> float:
    """The source second at a partial job's 0 (``SOURCE_START_SECONDS``)."""
    if not os.environ.get("MAX_SOURCE_MINUTES", "").strip():
        return 0.0
    try:
        return max(0.0, float(os.environ.get("SOURCE_START_SECONDS", 0) or 0))
    except ValueError:
        return 0.0


AGE_RESTRICTED_MESSAGE = ("This video is age-restricted on YouTube and could not be "
                          "opened. Download it and upload the file instead.")


def _content_block(error_text):
    """User-facing reason when the VIDEO (not the network) can't be fetched."""
    t = error_text.lower()
    if "private video" in t:
        return ("This video is private on YouTube. Set it to Unlisted (or Public) "
                "and try again, or upload the file instead.")
    if "members-only" in t or "join this channel" in t:
        return "This video is for channel members only. Upload the file instead."
    return None


def offers_audio_only(info) -> bool:
    """Whether an extraction lists an audio-only stream: what yt-dlp's
    ``bestaudio`` needs (a format with ``vcodec == "none"`` and an audio codec).
    A Twitch clip lists only muxed qualities, so fetching its audio ahead of
    the video always failed ("Requested format is not available")."""
    return any(isinstance(f, dict) and f.get("vcodec") == "none" and f.get("acodec") != "none"
               for f in (info.get("formats") or []))


def download_youtube_video(url, output_dir=".", on_audio=None, allow_paid=True,
                           cap_minutes=None, route_out=None, use_cache=False, audio_language=None,
                           light=False, light_out=None, source_evidence=None, source_short_edge=None):
    """Download ``url`` with only public addresses resolvable (ssrf_guard): the
    checked URL is not the only one yt-dlp talks to (redirects, URLs read out
    of an extracted page, a DNS answer that changes after the check).

    ``light``: a light copy instead of the whole source (light_source.py).
    ``light_out`` (a dict) then says what came back: ``mode`` "light" with the
    ``handle`` the windows are fetched from (None for a cached light copy), or
    "full" when a whole copy was at hand anyway (the download cache)."""
    import ssrf_guard
    import source_cache
    if audio_language is not None:
        from youtube_io import normalize_audio_language
        audio_language = normalize_audio_language(audio_language)
        if not audio_language or not source_cache.video_id(url):
            raise ValueError("Source audio selection needs a YouTube video URL and a language code.")
    if light and not source_short_edge and audio_language is None and is_youtube_url(url) and cap_minutes is None:
        return _download_light(url, output_dir, allow_paid=allow_paid, route_out=route_out,
                               use_cache=use_cache, light_out=light_out)
    # A YouTube video another job downloaded whole in the last hours is taken
    # from the download cache: no YouTube request, no account spent
    # (source_cache.py). Only for a job process (``use_cache``): a miss can
    # wait minutes for another job's download of the same video, which an
    # in-process caller on a shared executor must not; nor with a cap, which
    # expects the fetch itself to stop there.
    # Full-source cache entries use the standard download policy. High-quality
    # exports need their own rendition choice, even when a 1080p copy exists.
    cacheable = (use_cache and not source_short_edge and cap_minutes is None and source_cache.enabled()
                 and bool(source_cache.video_id(url)))
    if not cacheable:
        with ssrf_guard.guarded():
            return _download_youtube_video(url, output_dir, on_audio=on_audio,
                                           allow_paid=allow_paid, cap_minutes=cap_minutes,
                                           route_out=route_out, audio_language=audio_language, may_wait=use_cache,
                                           source_evidence=source_evidence, source_short_edge=source_short_edge)
    hit = source_cache.fetch(url, output_dir, audio_language=audio_language)
    if hit is None:
        with source_cache.claim(url, audio_language=audio_language):
            # The job we waited for may have just stored it.
            hit = source_cache.fetch(url, output_dir, audio_language=audio_language)
            if hit is None:
                route = route_out if isinstance(route_out, dict) else {}
                with ssrf_guard.guarded():
                    path, title = _download_youtube_video(
                        url, output_dir, on_audio=on_audio, allow_paid=allow_paid,
                        cap_minutes=cap_minutes, route_out=route, audio_language=audio_language, may_wait=True,
                        source_evidence=source_evidence)
                if source_cache.is_whole_free_download(route):
                    source_cache.store(url, path, title, audio_language=audio_language)
                return path, title
    route = {"winner": "cache", "paid_bytes": 0, "attempts": []}
    if isinstance(route_out, dict):
        route_out.update(route)
    if source_evidence is not None:
        from highlight_signals import normalize_replay
        kept = source_cache.info_get(url) or {}
        source_evidence["replay"] = normalize_replay((kept.get("info") or {}).get("heatmap"))
    print("PROXY_ROUTE=" + json.dumps(route, ensure_ascii=False))
    return hit



def _download_light(url, output_dir, allow_paid, route_out, use_cache, light_out):
    """The light copy of a YouTube source, through the usual routes and the
    download cache's light entries. A whole copy already cached costs nothing
    and wins: the job renders from it as any other."""
    import ssrf_guard
    import source_cache
    out = light_out if isinstance(light_out, dict) else {}
    cacheable = use_cache and source_cache.enabled() and bool(source_cache.video_id(url))
    if cacheable and source_cache.has(url):
        out["mode"] = "full"
        return download_youtube_video(url, output_dir, allow_paid=allow_paid,
                                      route_out=route_out, use_cache=True)
    route = route_out if isinstance(route_out, dict) else {}
    # A cached light copy brings no extraction with it: the windows are then
    # fetched with the one this video's probe left (_window_route). With none
    # left, a fresh light copy (and its extraction) costs a fraction of the
    # whole download the windows would otherwise fall back to.
    if cacheable and _window_route(url, None) is None:
        cacheable = False
    if cacheable:
        hit = source_cache.fetch_light(url, output_dir)
        if hit is None:
            with source_cache.claim_light(url):
                hit = source_cache.fetch_light(url, output_dir)
                if hit is None:
                    with ssrf_guard.guarded():
                        path, title = _download_youtube_video(
                            url, output_dir, allow_paid=allow_paid, route_out=route,
                            may_wait=True, light_out=out)
                    if route.get("winner") and not route.get("ranged"):
                        source_cache.store_light(url, path, title)
                    return path, title
        out.update(mode="light", handle=None)
        route.clear()
        route.update({"winner": "cache-light", "paid_bytes": 0, "attempts": [], "light": True})
        print("PROXY_ROUTE=" + json.dumps(route, ensure_ascii=False))
        return hit
    with ssrf_guard.guarded():
        return _download_youtube_video(url, output_dir, allow_paid=allow_paid,
                                       route_out=route, may_wait=use_cache, light_out=out)


def _window_route(url, handle):
    """``(info, proxy, paid)`` the windows are fetched with: the extraction the
    light copy came from, else the one this video's probe kept (same exit,
    never the per-GB proxy). None when there is neither."""
    if handle and isinstance(handle.get("info"), dict):
        return handle["info"], handle.get("proxy"), bool(handle.get("paid"))
    try:
        import source_cache
        kept = source_cache.info_get(url, need_seconds=600)
        if not kept:
            return None
        statics = [p.strip() for p in os.environ.get("STATIC_PROXY_URLS", "").split(",")
                   if p.strip()]
        for proxy in [None] + statics:
            if source_cache.route_key(proxy) == kept["route"]:
                return kept["info"], proxy, False
    except Exception:
        pass
    return None


def fetch_light_windows(url, handle, light_copy, clips, duration, output_dir, route=None,
                        spans=None, offset=0.0):
    """Fetch the full-quality windows around ``clips`` (light_source.py).

    Returns the job's ``light_source.Windows``, or None when they could not
    all be fetched: the caller then downloads the whole source as before.
    ``route`` (the download's PROXY_ROUTE summary) gets the windows' bytes, so
    the ledger and the static proxies' budget count them. ``offset``: the
    source second at the light copy's 0 (a partial job's picked stretch): the
    clips, the plan and the windows are in the light copy's times, the stream
    is read at those times plus the offset."""
    import copy as _copy
    import light_source
    import ssrf_guard
    if spans is None:
        spans = light_source.plan_windows(clips, duration)
    if not spans or len(spans) > light_source.MAX_WINDOWS:
        return None
    picked = _window_route(url, handle)
    if picked is None:
        print("   ℹ️ No extraction to fetch the clip windows from.")
        return None
    info, proxy, paid = picked
    statics = [p.strip() for p in os.environ.get("STATIC_PROXY_URLS", "").split(",") if p.strip()]
    started = time.time()
    fetched, total = [], 0
    ok = False
    err = None
    hls = False
    try:
        with ssrf_guard.guarded():
            opts = {"quiet": True, "no_warnings": True, "proxy": proxy or "",
                    "format": light_source.window_format(720 if paid else 1080)}
            with yt_dlp.YoutubeDL(opts) as ydl:
                res = ydl.process_ie_result(_copy.deepcopy(info), download=False)
                fmt = (res.get("requested_formats") or [res])[0]
                if not fmt.get("url"):
                    raise light_source.WindowFetchError("no full-quality stream link")
                from yt_dlp.networking import Request
                headers = dict(fmt.get("http_headers") or {})
                # No DASH stream for this video: the HLS one (light_source).
                hls = str(fmt.get("protocol") or "").startswith("m3u8")

                def _get(first, last):
                    req = Request(fmt["url"], headers={**headers, "Range": f"bytes={first}-{last}"})
                    with ydl.urlopen(req) as resp:
                        return resp.read()

                def _get_whole(link):
                    with ydl.urlopen(Request(link, headers=headers)) as resp:
                        return resp.read()

                segments = None
                sidx_index = None
                if hls:
                    playlist = _get_whole(fmt["url"])
                    total += len(playlist)
                    segments = light_source.parse_m3u8(
                        playlist.decode("utf-8", "replace"), fmt["url"])
                else:
                    init_bytes, dash_segs, head_n = light_source.fetch_sidx_index(_get)
                    total += head_n
                    sidx_index = (init_bytes, dash_segs)

                def _fetch_one(item):
                    k, (s, e) = item
                    part = os.path.join(output_dir, f".light-part-{k}.{'ts' if hls else 'mp4'}")
                    out = os.path.join(output_dir, f"{light_source.WINDOW_PREFIX}{k}.mp4")
                    try:
                        if hls:
                            s0, s1, n = light_source.fetch_window_hls(
                                _get_whole, segments, s + offset, e + offset, part)
                        else:
                            s0, s1, n = light_source.fetch_window_video(
                                _get, s + offset, e + offset, part, index=sidx_index)
                        s0, s1 = s0 - offset, s1 - offset
                        light_source.mux_window(part, light_copy, s0, s1, out)
                    finally:
                        with contextlib.suppress(OSError):
                            os.remove(part)
                    return k, {"file": out, "start": s0, "end": s1, "bytes": n}

                try:
                    win_workers = max(1, int(os.environ.get("LIGHT_WINDOW_WORKERS", "6") or 6))
                except ValueError:
                    win_workers = 6
                items = list(enumerate(spans))
                if win_workers > 1 and len(items) > 1:
                    results = [None] * len(items)
                    with ThreadPoolExecutor(max_workers=min(win_workers, len(items))) as ex:
                        futs = [ex.submit(_fetch_one, it) for it in items]
                        first_err = None
                        for fut in futs:
                            try:
                                k, entry = fut.result()
                                results[k] = entry
                                fetched.append(entry)
                                total += entry["bytes"]
                            except Exception as exc:
                                if first_err is None:
                                    first_err = exc
                        if first_err is not None:
                            raise first_err
                    fetched = [r for r in results if r is not None]
                else:
                    for it in items:
                        _k, entry = _fetch_one(it)
                        total += entry["bytes"]
                        fetched.append(entry)
        ok = True
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:200]}"
        print(f"   ⚠️ Clip windows not fetched ({err}): downloading the whole source.")
        for w in fetched:
            with contextlib.suppress(OSError):
                os.remove(w["file"])
    secs = sum(w["end"] - w["start"] for w in fetched)
    if isinstance(route, dict):
        attempt = {"label": "light-windows", "ok": ok, "bytes": total, "paid": paid,
                   "static": bool(proxy) and proxy in statics}
        if err:
            attempt["error"] = err
        route.setdefault("attempts", []).append(attempt)
        if paid:
            route["paid_bytes"] = int(route.get("paid_bytes") or 0) + total
        route["bytes_total"] = int(route.get("bytes_total") or 0) + total
        route["light"] = {"windows": len(fetched), "window_s": round(secs, 1),
                          "window_bytes": total, "source_s": round(float(duration or 0), 1),
                          "wall_s": round(time.time() - started, 1), "ok": ok, "hls": hls}
        print("PROXY_ROUTE=" + json.dumps(route, ensure_ascii=False))
        if route.get("paid_bytes"):
            print(f"PROXY_BYTES={int(route['paid_bytes'])}")
    if not ok:
        return None
    light_source.write_plan(output_dir, light_copy, fetched)
    print(f"🎯 Fetched {len(fetched)} full-quality window(s), {secs:.0f}s of "
          f"{float(duration or 0):.0f}s, {total / 1e6:.1f} MB in {time.time() - started:.1f}s.")
    return light_source.read_plan(output_dir)["windows"]


def save_light_handle(output_dir, handle, light_copy, route):
    """Keep what the windows of a light copy are fetched with, for a worker's
    job (``--prepare-only``): the extraction and which exit it came through,
    as a route key (never the proxy URL: it carries credentials). A dot file
    of this host's job directory, never sent anywhere."""
    import light_source
    import source_cache
    if not handle or not isinstance(handle.get("info"), dict):
        return False
    data = {"route": source_cache.route_key(handle.get("proxy")), "paid": bool(handle.get("paid")),
            "source": os.path.basename(light_copy), "download_route": route or {},
            "offset": float(reserved_offset()), "info": handle["info"]}
    write_json_atomic(os.path.join(output_dir, light_source.HANDLE_FILE), data)
    return True


def load_light_handle(output_dir):
    """``(handle, light copy path, download route)`` saved by
    ``save_light_handle``, with the exit found again among this host's own
    routes, or None."""
    import light_source
    import source_cache
    try:
        with open(os.path.join(output_dir, light_source.HANDLE_FILE)) as f:
            data = json.load(f)
        info, key = data["info"], str(data["route"])
        source = os.path.basename(str(data["source"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(info, dict) or not source or source.startswith("."):
        return None
    try:
        offset = float(data.get("offset") or 0)
    except (TypeError, ValueError):
        return None
    if not (0.0 <= offset < 10 ** 6):
        return None
    paid = (os.environ.get("PROXY_URL", "").strip() or None) if data.get("paid") else None
    routes = [None] + [p.strip() for p in os.environ.get("STATIC_PROXY_URLS", "").split(",")
                       if p.strip()] + ([paid] if paid else [])
    for proxy in routes:
        if source_cache.route_key(proxy) == key:
            route = data.get("download_route") if isinstance(data.get("download_route"), dict) else {}
            return ({"info": info, "proxy": proxy, "paid": bool(data.get("paid")) and proxy == paid,
                     "offset": offset},
                    os.path.join(output_dir, source), route)
    return None


def fetch_windows_for_worker(url, output_dir):
    """``main.py --fetch-windows``: the windows a remote worker asked for
    (light_source.WANT_FILE), fetched here with the job's saved extraction.
    Exit code 0 when the plan is written."""
    import light_source
    loaded = load_light_handle(output_dir)
    spans = light_source.read_want(output_dir)
    if loaded is None or not spans:
        print("❌ Nothing to fetch the windows with.")
        return 1
    handle, light_copy, route = loaded
    if not os.path.isfile(light_copy):
        print("❌ The light copy is gone.")
        return 1
    windows = fetch_light_windows(url, handle, light_copy, None, _media_seconds(light_copy),
                                  output_dir, route=dict(route), spans=spans,
                                  offset=float(handle.get("offset") or 0))
    return 0 if windows is not None else 1


def wait_for_remote_windows(output_dir, spans, timeout=None):
    """On a remote worker: ask (through worker.py) for the windows, then wait
    for them to land in ``output_dir``. ``light_source.Windows`` or None."""
    import light_source
    timeout = float(os.environ.get("LIGHT_WINDOWS_WAIT_SECONDS", "900")) if timeout is None else timeout
    failed = os.path.join(output_dir, light_source.FAILED_FILE)
    with contextlib.suppress(OSError):
        os.remove(failed)
    print("LIGHT_WINDOWS_WANTED " + json.dumps([[round(s, 3), round(e, 3)] for s, e in spans]),
          flush=True)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if os.path.exists(failed):
            return None
        # worker.py writes the plan last, once every window file is in.
        plan = light_source.read_plan(output_dir)
        if plan is not None:
            return plan["windows"]
        time.sleep(1)
    return None


def _stored_extraction(url, attempts, paid_proxy, need_seconds=0):
    """``(label, extractor args, format, proxy, cookies, info)``: the attempt
    that can download from the extraction this video's probe kept
    (``source_cache.info_get``), or None.

    The same exit as the probe (media links are bound to the address that
    asked for them), the same client list, and never the per-GB proxy.
    ``need_seconds``: how long the links must still live past the usual
    margin (the length of a ranged fetch). The attempt comes back without the
    cookies: nothing in it is a request of the account. What
    comes back is yt-dlp's own result, written by this host's probe into a
    dot directory nothing else writes."""
    try:
        import source_cache
        if not is_youtube_url(url):
            return None
        kept = source_cache.info_get(url, need_seconds=need_seconds)
        if not kept:
            return None
        want = json.dumps(kept.get("args"), sort_keys=True)
        for label, ea, fmt, proxy, cookies in attempts:
            if paid_proxy and proxy == paid_proxy:
                continue
            if (source_cache.route_key(proxy) == kept["route"]
                    and json.dumps(ea, sort_keys=True) == want):
                return label, ea, fmt, proxy, False, kept["info"]
    except Exception:
        pass
    return None


def _forget_extraction(url):
    try:
        import source_cache
        source_cache.info_drop(url)
    except Exception:
        pass


def _download_youtube_video(url, output_dir=".", on_audio=None, allow_paid=True,
                            cap_minutes=None, route_out=None, audio_language=None, may_wait=False,
                            light_out=None, source_evidence=None, source_short_edge=None):
    """
    Downloads a YouTube video using yt-dlp.
    Returns the path to the downloaded video and the video title.

    ``on_audio(path, duration)``: when given, the audio track is also fetched
    on its own, in parallel, and handed over as soon as it lands, so the
    caller can transcribe while the (much larger) video is still coming. It is
    the same audio format the merged mp4 gets. Never on the per-GB proxy.

    In-process callers (the API itself, not a job's main.py) pass what a job
    gets through its env: ``allow_paid=False`` drops ``PROXY_URL`` (daily
    budget hit), ``cap_minutes`` bounds the fetch like ``SOURCE_CAP_MINUTES``,
    and ``route_out`` (a dict) receives the route summary so the caller can
    record paid bytes in the proxy ledger.
    """
    # SSRF guard: block non-http(s) schemes and private/loopback/metadata hosts
    # before handing the URL to yt-dlp.
    from security_utils import assert_public_url
    assert_public_url(url)
    # Throwaway hosts agents fall back to (tmpfiles.org) hand out short-lived
    # signed links; refresh through the host's page so yt-dlp gets the file.
    import file_hosts
    url = file_hosts.resolve(url)
    # Cloud mode rejects these at the probe; this is the self-host path.
    from yt_clients import NotASingleVideo, youtube_non_video_reason
    reason = youtube_non_video_reason(url)
    if reason:
        raise NotASingleVideo(f"This link is {reason}.")

    youtube = is_youtube_url(url)
    twitch_vod = bool(twitch_signals.parse_vod_id(url))
    source_name = "YouTube" if youtube else "Twitch" if twitch_vod else "the source URL"
    print(f"🔍 Debug: yt-dlp version: {yt_dlp.version.__version__}")
    print(f"📥 Downloading video from {source_name}...")
    step_start_time = time.time()

    # The account this video uses (one of YOUTUBE_COOKIES, YOUTUBE_COOKIES_2,
    # ...), as a private cookie file. Never print its CONTENT: it is a live
    # YouTube session.
    # With every account resting, a job's download waits for one to wake
    # instead of asking a limited one again (yt_account.REST_WAIT). Not a
    # download that runs inside the API (``may_wait`` False): its caller is
    # somebody waiting on a request.
    if may_wait and is_youtube_url(url):
        yt_account.wait_for_awake(say=lambda left: print(
            f"⏳ Every YouTube account is resting: waiting up to {left / 60:.0f} min for one."))
    yt_session = yt_account.Session() if youtube else None
    cookies_path = yt_session.path if yt_session else None
    if cookies_path:
        print(f"🍪 Using YouTube account {yt_session.account + 1} of "
              f"{len(yt_account.accounts())}.")
    elif youtube:
        print("⚠️ YOUTUBE_COOKIES env var not found.")
    
    # Optional HTTP proxy. Set PROXY_URL to route downloads through it; unset
    # (self-host) goes direct as before.
    _proxy = (os.environ.get("PROXY_URL", "").strip() or None) if allow_paid else None
    if _proxy:
        print("🌐 Using proxy for download.")

    # Flat-rate static ISP proxies (STATIC_PROXY_URLS, comma-separated), tried
    # BEFORE the per-GB proxy: dedicated IPs with unlimited traffic, so their
    # bandwidth costs nothing per job and carries no 720p cost cap. Rotated per
    # job to spread load (and YouTube's attention) across the pool. PROXY_URL
    # stays the paid last resort — with STATIC_PROXY_URLS unset the behavior is
    # byte-identical to before.
    _statics = [p.strip() for p in
                os.environ.get("STATIC_PROXY_URLS", "").split(",") if p.strip()]
    if _statics:
        # The account's own exit first (yt_account.home_exit): each account
        # leaves through the same address every time. With no account, any.
        if cookies_path:
            k = yt_account.home_exit(yt_session.account, len(_statics))
        else:
            import random as _random
            k = _random.randrange(len(_statics))
        _statics = _statics[k:] + _statics[:k]
        print(f"🌐 {len(_statics)} static ISP proxies configured.")

    # Two download strategies, tried in order so a break in the HD path degrades
    # gracefully instead of failing the whole job: an HD attempt first, then a
    # conservative fallback (also the only strategy for self-host).
    _bgutil_http = os.environ.get("BGUTIL_BASE_URL", "").strip()
    _bgutil_script = os.environ.get("BGUTIL_SCRIPT_PATH", "").strip()
    # Client lists live in yt_clients.py (shared with the duration probe):
    # explicit `default,mweb` because the authed defaults alone return
    # "Video unavailable" on a share of videos, from every IP, and that was
    # what fed the per-GB proxy (6-sep-2026, verified in the prod container).
    from yt_clients import hd_extractor_args, fallback_extractor_args
    hd_args = hd_extractor_args(_bgutil_http, _bgutil_script)
    fallback_args = fallback_extractor_args(_bgutil_http, _bgutil_script)

    # Cap at 720p ONLY when the bytes actually go through the PER-GB paid proxy
    # — that cap exists to control bandwidth cost, and the direct attempt and
    # the flat-rate static proxies have none.
    #
    # This is per-attempt on purpose. Deciding it once from `_proxy` capped the
    # DIRECT attempt too, so with DIRECT_FIRST=1 (which serves most downloads)
    # every YouTube source arrived at 720p and, since the reframe inherits the
    # source height, 80% of delivered clips came out 406x720 (audited 25-jul-2026).
    def _hd_fmt_for(capped):
        if source_short_edge and not capped:
            return youtube_io.HIGH_SOURCE_FORMAT
        if audio_language:
            height = 720 if capped else 1080
            preferred = (f'bestvideo[vcodec^=avc1][height<={height}][ext=mp4]+bestaudio[ext=m4a]/'
                         f'bestvideo[vcodec^=avc1][height<={height}]+bestaudio/'
                         f'bestvideo[height<={height}]+bestaudio[ext=m4a]/'
                         f'bestvideo[height<={height}]+bestaudio/'
                         f'best[height<={height}][ext=mp4]/best[height<={height}]')
            return preferred if capped else preferred + '/bestvideo+bestaudio/best'
        if capped:
            return ('bestvideo[vcodec^=avc1][height<=720][ext=mp4]+bestaudio[ext=m4a]/'
                    'bestvideo[vcodec^=avc1][height<=720]+bestaudio/'
                    'best[height<=720][ext=mp4]/best[height<=720]/best')
        return ('bestvideo[vcodec^=avc1][height<=1080][ext=mp4]+bestaudio[ext=m4a]/'
                'bestvideo[vcodec^=avc1][height<=1080]+bestaudio/'
                'best[height<=1080][ext=mp4]/best[ext=mp4]/best')

    import youtube_io
    downloader_runtime = youtube_io.runtime_options()

    def _base_opts(extractor_args, proxy, cookies=True):
        return {
            'quiet': False, 'verbose': True, 'no_warnings': False,
            # No progress lines: one per update of every download filled the
            # API log, rotating it away within minutes. The start, the
            # "Download completed" line, errors and retries still print.
            'noprogress': True,
            'cookiefile': cookies_path if (cookies and cookies_path) else None,
            'proxy': proxy, 'socket_timeout': 30, 'retries': 10, 'fragment_retries': 10,
            **downloader_runtime, 'cachedir': False,
            # A `watch?v=X&list=...` link is the one video the user was
            # watching, not the playlist: without this yt-dlp downloads every
            # entry of the list into the SAME outtmpl (the title is the
            # playlist's), paying for all of them and keeping the last.
            'noplaylist': True,
            'extractor_args': extractor_args,
            'http_headers': {
                'User-Agent': (
                    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                    'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
                ),
            },
        }

    # Wire bytes actually pulled through the (paid) proxy, summed across
    # fragments/streams. Reported to app.py via the PROXY_BYTES= line below.
    _dl_bytes = {"total": 0, "partial": 0}
    _extracted = {}

    def _progress_hook(d):
        if d.get('status') == 'downloading':
            # Bytes of a fragment still in flight: a failed attempt has
            # already paid for these even though 'finished' never fires.
            _dl_bytes["partial"] = int(d.get('downloaded_bytes') or 0)
        elif d.get('status') == 'finished':
            _dl_bytes["partial"] = 0
            _dl_bytes["total"] += int(d.get('total_bytes')
                                      or d.get('total_bytes_estimate')
                                      or d.get('downloaded_bytes') or 0)

    _early = {"started": False}
    audio_track_seen = False

    # A job only paid for so many minutes (MAX_SOURCE_MINUTES: the quota-wall
    # offer; SOURCE_CAP_MINUTES: every metered job, a safety cap). yt-dlp used
    # to fetch the whole source anyway and cap_source_duration cut it after:
    # on a finished livestream (no duration, hours of 1080p60) that was GBs of
    # proxy and a job stuck downloading for tens of minutes. Past the cap (or
    # with no known duration) only the paid range plus a margin is fetched;
    # cap_source_duration still makes the exact cut afterwards.
    _range_cap = None
    if cap_minutes is not None:
        _range_cap = float(cap_minutes) * 60.0 + 60.0
    for _var, _margin in (() if cap_minutes is not None else
                          (("MAX_SOURCE_MINUTES", 5.0), ("SOURCE_CAP_MINUTES", 60.0))):
        _raw = os.environ.get(_var, "").strip()
        if _raw:
            try:
                _range_cap = float(_raw) * 60.0 + _margin
                if _var == "MAX_SOURCE_MINUTES":
                    # A picked stretch ends at start + length: fetch up to there
                    # (from 0, so the exact cut afterwards keeps its offsets).
                    _range_cap += float(os.environ.get("SOURCE_START_SECONDS", "0") or 0)
            except ValueError:
                pass
            break

    def _early_audio(info, extractor_args, proxy, cookies):
        """Fetch the audio track alone and hand it to on_audio (background).
        ``info`` is this thread's own copy of the extraction."""
        try:
            opts = {
                **_base_opts(extractor_args, proxy, cookies),
                'quiet': True, 'verbose': False, 'noprogress': True,
                'format': 'bestaudio[ext=m4a]/bestaudio',
                'outtmpl': os.path.join(output_dir, '.early_audio.%(ext)s'),
                'overwrites': True,
            }
            # Own thread: the guard is per thread, so it is entered again here.
            import ssrf_guard
            with ssrf_guard.guarded(), yt_dlp.YoutubeDL(opts) as ydl:
                res = ydl.process_ie_result(info, download=True)
            path = ((res.get('requested_downloads') or [{}])[0].get('filepath')
                    or res.get('filepath'))
            if path and os.path.exists(path):
                print(f"🎧 Audio ready ahead of the video: {os.path.basename(path)}")
                on_audio(path, info.get('duration'))
        except Exception as e:
            print(f"   ℹ️ Early audio skipped ({type(e).__name__}: {e}) — "
                  f"transcribing once the video is in.")

    def _attempt(extractor_args, fmt, proxy, cookies=True, info=None):
        import ssrf_guard
        nonlocal audio_track_seen
        _dl_bytes["total"] = 0
        _dl_bytes["partial"] = 0
        # Extracted ONCE, unprocessed, and handed to the download below: a
        # plain ydl.download([url]) ran the whole extraction again (player
        # clients, API JSON, m3u8), 4-9 s of round trips per attempt.
        # An extraction that sends the account's cookies takes one of the
        # account's slots and keeps its distance from the previous one
        # (yt_account): the account's request budget is shared by every job.
        # ``info``: the extraction the probe of this video left behind
        # (_stored_extraction): nothing is asked of YouTube but the media.
        if info is None:
            with (yt_session.request() if (cookies and cookies_path) else contextlib.nullcontext()):
                with yt_dlp.YoutubeDL(_base_opts(extractor_args, proxy, cookies)) as ydl:
                    info = ydl.extract_info(url, download=False, process=False)
        if (cookies and cookies_path and isinstance(info, dict)
                and info.get('_type') in ('url', 'url_transparent')):
            # A link that points at another video (a YouTube /clip/ is a
            # url_transparent to its video) needs a second extraction. It
            # sends the account's cookies, so it takes a slot of the account
            # like the first one, instead of running inside the download.
            with yt_session.request():
                with yt_dlp.YoutubeDL(_base_opts(extractor_args, proxy, cookies)) as ydl:
                    info = ydl.process_ie_result(info, download=False)
        # The answer this attempt downloads from: a light copy's windows come
        # from the same links, through the same exit, asking nobody again.
        _extracted.update(info=info, proxy=proxy)
        # Media URLs another program will fetch (ffmpeg on a ranged or HLS
        # download) resolve outside the Python guard: check them here. YouTube's
        # own CDN hosts are skipped (dozens of them, never internal).
        if not str(info.get('extractor_key') or info.get('ie_key') or '').lower().startswith('youtube'):
            ssrf_guard.assert_public_urls(info)
        sanitized = sanitize_filename(info.get('title', 'youtube_video'))
        if audio_language:
            if info.get('_type', 'video') != 'video':
                raise youtube_io.SourceAudioUnavailable(audio_language)
            info = youtube_io.select_audio_language(info, audio_language)
            audio_track_seen = True
            # Checkpoint identity also includes the filename. A CLI run in
            # the same directory with another audio choice needs fresh words.
            suffix = f"_audio-{audio_language}"
            sanitized = truncate_bytes(sanitized, MAX_TITLE_BYTES - len(suffix)) + suffix
        # Only when the whole source is far bigger than what was paid for: a
        # ranged fetch goes through ffmpeg at ~1-2.5x realtime, while a native
        # download of a source a bit over the cap takes seconds. A 21-min video
        # on a 19-min cap took 8 min ranged against ~30 s whole (prod,
        # 25-sep-2026); a finished 6.7 h livestream is ~13 GB whole.
        ranged = False
        # A light copy is fetched whole (a tenth of the bytes) and cut after:
        # a ranged fetch crawls through ffmpeg and may be cut short.
        if _range_cap and not isinstance(light_out, dict):
            _dur = info.get('duration')
            ranged = not _dur or float(_dur) > max(3 * _range_cap, _range_cap + 2700)
        # Once per download, and not on the per-GB proxy (that is paid bytes,
        # and it is the last resort anyway). Not for a ranged download either:
        # the early audio would be the whole source.
        # An explicit language must transcribe exactly the audio that won the
        # mux, including when a subsequent route supplied a different stream.
        if (on_audio and not audio_language and not _early["started"] and offers_audio_only(info) and not ranged
                and not (_proxy and proxy == _proxy)):
            _early["started"] = True
            # The copy is taken here, before this thread hands ``info`` to
            # process_ie_result (which adds keys to it): copied inside the
            # audio thread it raced that and failed with "dictionary changed
            # size during iteration".
            import copy
            threading.Thread(target=_early_audio, args=(copy.deepcopy(info), extractor_args, proxy, cookies),
                             daemon=True).start()
        expected = os.path.join(output_dir, f'{sanitized}.mp4')
        if os.path.exists(expected):
            os.remove(expected)
        dl_opts = {
            **_base_opts(extractor_args, proxy, cookies),
            'format': fmt,
            'outtmpl': os.path.join(output_dir, f'{sanitized}.%(ext)s'),
            'merge_output_format': 'mp4', 'overwrites': True,
            'progress_hooks': [_progress_hook, DownloadProgress()],
        }
        if source_short_edge and fmt == youtube_io.HIGH_SOURCE_FORMAT:
            dl_opts['format_sort'] = youtube_io.high_source_sort(source_short_edge)
        if twitch_vod and not ranged:
            dl_opts.update(twitch_hls_options())
        if audio_language:
            dl_opts['postprocessors'] = [{'key': 'FFmpegVideoRemuxer', 'preferedformat': 'mp4'}]
        _dl_bytes["ranged"] = ranged
        # What a ranged fetch must bring back: the whole range when the source
        # is known to be longer (always, when ranged with a duration).
        _dl_bytes["want_seconds"] = (_range_cap if ranged and info.get('duration') else 0)
        if ranged:
            from yt_dlp.utils import download_range_func
            dl_opts['download_ranges'] = download_range_func(None, [(0, _range_cap)])
            print(f"✂️ Source is {'of unknown length' if not info.get('duration') else 'longer than the paid minutes'}"
                  f": downloading only the first {_range_cap / 60:.0f} min.")
        guard = RangedFetchGuard(output_dir) if ranged else None
        final = os.path.join(output_dir, f'{sanitized}.mp4')
        try:
            with (guard or contextlib.nullcontext()), ssrf_guard.guarded_downloader(yt_dlp.YoutubeDL, dl_opts) as ydl:
                if info.get('_type', 'video') == 'video' and info.get('formats'):
                    ydl.process_ie_result(info, download=True)
                elif cookies and cookies_path:
                    # Extracts again with the account's cookies: inside one of
                    # its slots, like every cookie-bearing extraction.
                    with yt_session.request():
                        ydl.download([url])
                else:
                    ydl.download([url])
        except Exception:
            if not (guard and guard.fired):
                raise
            # Ended by the guard: ffmpeg closed the file under its working
            # name, and to yt-dlp that is a failed download.
            if not os.path.exists(final) and os.path.exists(final + ".part"):
                os.replace(final + ".part", final)
            # yt-dlp counted nothing for a download it calls failed: what is
            # on disk came through this route (the per-GB ledger reads it).
            if os.path.exists(final) and not (_dl_bytes["total"] + _dl_bytes["partial"]):
                _dl_bytes["total"] = os.path.getsize(final)
        slow = bool(guard and guard.fired)
        want = _dl_bytes.get("want_seconds") or 0
        if want or slow:
            got = _media_seconds(final)
            if slow and not got:
                raise RuntimeError(f"Ranged fetch ended ({guard.fired}) with nothing usable")
            if slow or ranged_cut_short(got, want):
                err = RangedDownloadCutShort(
                    f"Ranged download cut short: {got:.0f}s of {want:.0f}s"
                    + (f" ({guard.fired})" if slow else ""))
                err.sanitized = sanitized
                # Fetched again, a slow one is slow again: it is kept at once.
                err.slow = slow
                raise err
        if audio_language and not os.path.isfile(expected):
            raise RuntimeError("Could not prepare the requested audio as an MP4 video.")
        return sanitized

    # DIRECT_FIRST=1: try the server's own IP before spending proxy bandwidth.
    # Needs cookies + a PO-token provider — without both, YouTube flags the
    # datacenter IP after the first request (verified in prod, 21-jul-2026).
    _direct_first = (os.environ.get("DIRECT_FIRST", "").strip() == "1"
                     and (_proxy or _statics) and hd_args and cookies_path)

    # A fallback attempt runs anonymously when an HD attempt (with cookies)
    # already failed on the same route: the account cookies are what narrows
    # yt-dlp to the clients that die with "Video unavailable", and the
    # anonymous defaults were measured at 1080p on the same static IP. With
    # no HD path at all (self-host without a PO token provider) the fallback
    # is the only attempt, so it keeps the cookies the operator configured.
    # Every attempt asks for the same 1080p spec: the fallback used to ask
    # for `best[ext=mp4]/best`, the best single-file format, which on
    # YouTube is the 360p progressive one even with 1080p streams listed.
    _skip_statics = os.environ.get("DOWNLOAD_SKIP_STATICS", "").strip() == "1"
    if _skip_statics and _proxy and is_youtube_url(url):
        print("🌐 The probe found the static IPs bot-checked for this video: "
              "downloading through the paid proxy directly.")
    # A light copy (light_source.py): small video and the usual audio, on
    # every route; the full quality comes later, only around the clips.
    _light = isinstance(light_out, dict)
    if _light:
        import light_source
    attempts = [
        (label,
         fallback_args if label.startswith('fallback') else hd_args,
         light_source.light_format() if _light else _hd_fmt_for(capped),
         proxy,
         not (label.startswith('fallback') and hd_args))
        for label, capped, proxy in plan_download_attempts(
            _direct_first, _statics, _proxy, bool(hd_args), youtube=is_youtube_url(url),
            skip_statics=_skip_statics)
    ]
    if not youtube:
        print("🌐 Downloading the source directly.")

    sanitized_title = None
    last_err = None
    missing_audio = None
    used_proxy = False
    # Every attempt, with its bytes and failure text: printed as PROXY_ROUTE=
    # below so app.py can keep a durable trail of WHY a job reached the paid
    # proxy (the container log rotates within the hour; see cloud/proxy_ledger).
    attempt_log = []
    # Which exits are the flat-rate statics: their bytes count against the
    # provider's fair-usage threshold (cloud/static_proxy_budget.py).
    def _via_static(p):
        return bool(p) and p in _statics
    # The probe of this video asked YouTube the same question minutes ago and
    # kept the answer (source_cache.info_put): downloading from it spends no
    # request of a YouTube account. Only on the route that asked (media links
    # are bound to its address) and with the same client list; when it does
    # not work the attempts below run as if it had never been there.
    short_before = False
    stored = _stored_extraction(url, attempts, _proxy, need_seconds=_range_cap or 0)
    if stored is not None:
        label, ea, fmt, proxy, cookies, info = stored
        try:
            print(f"📥 Download attempt: {label} (extraction reused)")
            sanitized_title = _attempt(ea, fmt, proxy, cookies, info=info)
            attempt_log.append({"label": label, "ok": True, "paid": False, "reused": True,
                                "static": _via_static(proxy),
                                "bytes": _dl_bytes["total"] + _dl_bytes["partial"]})
            print(f"✅ Download succeeded ({label}).")
        except Exception as e:
            # A cut-short range counts as this route's first try: the next
            # attempt keeps what it gets (at most two long ranged fetches).
            short_before = isinstance(e, RangedDownloadCutShort)
            _forget_extraction(url)
            if getattr(e, "slow", False):
                # Ended for being slow: the part that came in is kept.
                sanitized_title = e.sanitized
                attempt_log.append({"label": label, "ok": True, "short": True, "slow": True,
                                    "paid": False, "reused": True, "static": _via_static(proxy),
                                    "bytes": _dl_bytes["total"] + _dl_bytes["partial"]})
                print(f"⚠️  {e}: keeping the part that came in ({label}).")
            else:
                attempt_log.append({"label": label, "ok": False, "paid": False, "reused": True,
                                    "static": _via_static(proxy),
                                    "bytes": _dl_bytes["total"] + _dl_bytes["partial"],
                                    "error": str(e)[:300]})
                print(f"⚠️  The reused extraction did not download ({str(e)[:160]}): asking YouTube again.")
                sanitized_title = None
    account_limited = False
    # Age-restricted: every account tried said no (or nobody is signed in).
    age_refused = False
    skip_told = False
    for label, ea, fmt, proxy, cookies in attempts:
        if sanitized_title is not None:
            break                 # the reused extraction already has the file
        if cookies and cookies_path and yt_session.spent:
            # YouTube said twice for this video (or, during a cooldown, to
            # everybody) that the account is limited: one more request with
            # its cookies gets the same answer and counts against the account
            # again. One answer is not enough to stop: the limit is often on
            # one exit IP only, and the next static route gets the video.
            if not skip_told:
                print("⏳ The YouTube account is limited: skipping the rest of "
                      "the attempts that use it.")
                skip_told = True
            account_limited = True
            attempt_log.append({"label": label, "ok": False, "bytes": 0, "paid": False,
                                "error": "skipped: the YouTube account is cooling down"})
            continue
        if (proxy is not None and proxy == _proxy and last_err is not None
                and not isinstance(last_err, (RangedDownloadCutShort, youtube_io.SourceAudioUnavailable))
                and not static_failure_warrants_paid(last_err)):
            # The free routes failed for a reason another IP cannot fix (a
            # removed video, a country block): the per-GB proxy would only pay
            # to hear the same answer. A cut-short range or a missing audio
            # track depends on the route, so those still go on.
            print(f"⏭️  Not trying the paid proxy ({label}): the last failure is not one another "
                  f"IP can fix ({str(last_err)[:160]}).")
            attempt_log.append({"label": label, "ok": False, "bytes": 0, "paid": False,
                                "error": "skipped: a failure another IP cannot fix"})
            continue
        # A 403 on the media fetch is usually transient: the googlevideo URL is
        # bound to the IP that extracted it, and the residential proxy rotates
        # its exit IP between requests. Retrying re-extracts and usually lands
        # on a consistent IP (3 of 62 downloads hit this on 22-jul-2026).
        for retry in range(2):
            try:
                print(f"📥 Download attempt: {label}" + (f" (retry {retry})" if retry else ""))
                sanitized_title = _attempt(ea, fmt, proxy, cookies)
                if cookies and cookies_path:
                    yt_session.ok()
                # Only bytes through the PER-GB proxy cost money; direct and
                # the flat-rate static proxies are free bandwidth for the
                # monthly counter's purposes.
                used_proxy = proxy is not None and proxy == _proxy
                attempt_log.append({"label": label, "ok": True,
                                    "bytes": _dl_bytes["total"] + _dl_bytes["partial"],
                                    "paid": used_proxy, "static": _via_static(proxy)})
                print(f"✅ Download succeeded ({label}).")
                break
            except Exception as e:
                slow = getattr(e, "slow", False)
                if isinstance(e, RangedDownloadCutShort) and (retry == 1 or short_before or slow):
                    # Cut short twice on this route, or ended for being slow:
                    # keep what came in rather than walk the other routes (and
                    # the per-GB proxy) for a range. The job is billed for the
                    # source it got (app.py).
                    sanitized_title = e.sanitized
                    used_proxy = proxy is not None and proxy == _proxy
                    entry = {"label": label, "ok": True, "short": True,
                             "bytes": _dl_bytes["total"] + _dl_bytes["partial"],
                             "paid": used_proxy, "static": _via_static(proxy)}
                    if slow:
                        entry["slow"] = True
                    attempt_log.append(entry)
                    print(f"⚠️  {e}{'' if slow else ' again'}: keeping the part that came in ({label}).")
                    break
                last_err = e
                if isinstance(e, youtube_io.SourceAudioUnavailable):
                    missing_audio = e
                attempt_log.append({"label": label, "ok": False,
                                    "bytes": _dl_bytes["total"] + _dl_bytes["partial"],
                                    "paid": proxy is not None and proxy == _proxy,
                                    "static": _via_static(proxy),
                                    "error": str(e)[:300]})
                print(f"⚠️  Download attempt '{label}' failed: {str(e)[:200]}")
                if yt_session and cookies and yt_account.is_rate_limit(str(e)):
                    account_limited = True
                    if yt_session.limited():
                        print(f"🔁 Moving this video to YouTube account "
                              f"{yt_session.account + 1}.")
                    break       # not again on this route; the next one may differ
                if yt_session and yt_account.is_age_gate(str(e)):
                    # Age-restricted, and this account is not age-verified
                    # (or nobody is signed in). Another account may be: the
                    # next route uses it. With none left, no other route or
                    # proxy can help: the video is the problem.
                    if cookies and cookies_path and yt_session.age_gated():
                        print(f"🔞 Age-restricted video: moving it to YouTube account "
                              f"{yt_session.account + 1}.")
                    else:
                        age_refused = True
                    break
                if cookies and cookies_path and yt_account.is_drm(str(e)):
                    # Protected formats only: that is what YouTube serves
                    # some accounts for every video. Another account gets
                    # this one on the next route; with none left the video
                    # is protected for everybody and the attempts go on.
                    if yt_session.drm_refused():
                        print(f"🔁 YouTube serves this account protected formats: moving "
                              f"the video to YouTube account {yt_session.account + 1}.")
                        break
                # An exit that refuses the tunnel answers the same a second
                # time: the next route is the retry. A connection that never
                # came up on a site without a paid route is worth one more go.
                retryable = (('403' in str(e) or 'Forbidden' in str(e))
                             and not exit_refused(e)) or (
                                 not youtube and transient_connection(e)) or (
                                 isinstance(e, RangedDownloadCutShort))
                if not retryable or retry == 1:
                    break
                time.sleep(3)
        if sanitized_title is not None:
            break
        if (not youtube and proxy is not None and last_err is not None
                and not exit_refused(last_err)):
            # This exit reached the site and the download still failed:
            # another exit gets the same answer. Only a refused tunnel moves
            # on to the next static.
            break
        # The video itself is off limits: another route (or the paid proxy)
        # cannot change that, so stop instead of spending every attempt.
        if last_err is not None and _content_block(str(last_err)):
            break
        if age_refused:
            break

    if sanitized_title is None and isinstance(route_out, dict):
        # A failed download still paid for its proxied attempts.
        route_out.update({"winner": None, "attempts": attempt_log, "paid_bytes": sum(
            int(a.get("bytes") or 0) for a in attempt_log if a.get("paid"))})

    if youtube and sanitized_title is None and last_err is not None and _content_block(str(last_err)):
        print(f"❌ {_content_block(str(last_err))}")
        raise last_err

    if sanitized_title is None and age_refused and not account_limited:
        # Not while an account was only rate-limited: that one may be
        # age-verified, and the job is retried after the cooldown below.
        print(f"❌ {AGE_RESTRICTED_MESSAGE}")
        raise last_err

    if sanitized_title is None and missing_audio and not audio_track_seen and not account_limited:
        print(f"❌ {missing_audio}")
        raise missing_audio

    if sanitized_title is None and account_limited:
        # Not the video's fault and not worth a failure: app.py puts the job
        # back in line once the cooldown is over (consumed there, like
        # PROXY_BYTES; never shown to the user).
        print(f"YT_ACCOUNT_LIMITED {yt_account.cooling_down():.0f}", flush=True)
        if last_err is None:      # every attempt needed the account
            last_err = RuntimeError("The YouTube account is rate-limited by YouTube.")

    if sanitized_title is None:
        message = f"Could not download the video from {source_name}. Check that it is available or upload a local copy."
        raise RuntimeError(message) from last_err

    downloaded_file = os.path.join(output_dir, f'{sanitized_title}.mp4')
    if not os.path.exists(downloaded_file):
        for f in os.listdir(output_dir):
            if f.startswith(sanitized_title) and f.endswith('.mp4'):
                downloaded_file = os.path.join(output_dir, f)
                break

    # Paid bytes across EVERY attempt that used the per-GB proxy, failed ones
    # included: a paid attempt that died after three 10 MB fragments was
    # billed for them even though a later attempt won.
    paid_bytes = sum(int(a.get("bytes") or 0) for a in attempt_log if a.get("paid"))
    route = {
        "winner": attempt_log[-1]["label"] if attempt_log and attempt_log[-1].get("ok") else None,
        "paid_bytes": paid_bytes,
        "attempts": attempt_log,
        # Only the paid minutes were fetched: not the whole source.
        "ranged": bool(_dl_bytes.get("ranged")),
        # What the download cost in bytes against what it holds: the baseline
        # for cutting the bytes a job fetches (bytes per second of source).
        "bytes_total": sum(int(a.get("bytes") or 0) for a in attempt_log),
        **_media_facts(downloaded_file),
    }
    if _light:
        route["light"] = True
        light_out.update(mode="light", handle={
            "info": _extracted.get("info"), "proxy": _extracted.get("proxy"),
            "paid": bool(_proxy) and _extracted.get("proxy") == _proxy})
    if isinstance(route_out, dict):
        route_out.update(route)
    if source_evidence is not None and youtube:
        from highlight_signals import normalize_replay
        source_evidence["replay"] = normalize_replay((_extracted.get("info") or {}).get("heatmap"))
    print("PROXY_ROUTE=" + json.dumps(route, ensure_ascii=False))
    if paid_bytes:
        # Machine-parseable marker consumed by app.py's log reader for the
        # monthly proxy-bandwidth counter. Not shown to clients (log filter).
        print(f"PROXY_BYTES={paid_bytes}")
    print(f"✅ Video downloaded in {time.time() - step_start_time:.2f}s: {downloaded_file}")
    return downloaded_file, sanitized_title

def _media_facts(path):
    """{"file_bytes", "source_s", "height"} of a downloaded file, as plain
    numbers for the PROXY_ROUTE trail; whatever cannot be read is left out."""
    out = {}
    try:
        out["file_bytes"] = int(os.path.getsize(path))
    except (OSError, TypeError):
        return out
    try:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0
        cap.release()
        if fps > 0 and frames > 0:
            out["source_s"] = round(float(frames) / float(fps), 1)
        if height > 0:
            out["height"] = int(height)
    except Exception:
        pass
    return out


def finalize_clip_passthrough(input_video, final_output_video):
    """Keep the clip's native framing (for horizontal/16:9 output).

    The input is the freshly encoded cut, so a stream-copy remux is enough to
    add +faststart — re-encoding here would only cost time and quality.
    """
    if os.path.exists(final_output_video):
        os.remove(final_output_video)
    print(f"🎬 Passthrough (native framing): {input_video}")
    cmd = [
        'ffmpeg', '-y', '-i', input_video,
        '-c', 'copy', *METADATA_SCRUB, '-movflags', '+faststart',
        final_output_video,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800)
    print(f"✅ Clip saved to {final_output_video}")
    return True


def auto_caption_clip(clip_path, transcript, clip_start, clip_end, split_ranges=None,
                      plan_only=False, mark=False, style=None):
    """Burn the default caption style onto a finished clip.

    ``split_ranges``: (start, end) stretches, in clip seconds, rendered with
    the SPLIT layout; captions there sit on the seam between the two speakers
    instead of the bottom. None reads the render's own sidecar next to
    ``clip_path`` (layout_ranges), which is where recut hands it over.

    Captions are mandatory for short-form to land, but they were opt-in behind a
    modal and only 9% of delivered clips ever got them (prod audit, 25-jul-2026).
    So every clip now ships captioned by default.

    The captioned file is written ALONGSIDE the clip as
    ``subtitled_<ts>_<clip>.mp4`` — the same convention /api/subtitle uses — so
    the untouched original stays on disk and re-styling from the modal replaces
    the captions instead of burning a second layer over them.

    Returns the captioned path, or None when captions were skipped (silent
    video, no words in range, AUTO_CAPTIONS=0, or any failure — a caption
    problem must never cost the user the clip they already paid for).

    ``plan_only`` writes the .ass but burns nothing: returns (vf,
    generation_id, ass path) for auto_hook_clip to burn in the same pass as
    the hook.

    ``mark`` (free plan): the same ffmpeg also writes the served ``wm_`` copy
    of the captioned file, so mark_delivery finds it made. With CLEAN_LAZY=1
    only that copy is encoded and the returned clean file is kept as a recipe
    (clean_twin.py) until an upgrade or an edit asks for it.
    """
    if os.environ.get("AUTO_CAPTIONS", "1").strip() == "0":
        return None
    if not transcript or not transcript.get('segments'):
        return None  # silent video: nothing to caption
    try:
        import subtitles as _subs
        # ``style``: a CAPTION_PRESETS entry to burn instead of the default
        # look (pro mode's captions); what it does not name stays the default.
        style = {**_subs.AUTO_CAPTION_STYLE, **(style or {})}
        output_dir = os.path.dirname(clip_path)
        stem = os.path.basename(clip_path)
        generation_id = int(time.time())
        # The output name MUST stay exactly "subtitled_<ts>_<clip filename>":
        # the modal's walk-back and _canonical_clip_file both reconstruct the
        # clean original from it, so trimming the stem here would orphan the
        # pair. Length is bounded upstream instead, by MAX_TITLE_BYTES at
        # download time. A legacy clip whose name predates that budget can still
        # overflow — that raises OSError 36, which the except below turns into
        # "ship the clip uncaptioned" rather than a broken filename.
        # The .ass path is interpolated INTO an ffmpeg filter string
        # (-vf ass='...'), where a literal apostrophe closes the quote and
        # breaks the filter. Titles carry apostrophes constantly in English
        # ("Earth's", "Don't"), so this name must stay free of the clip stem —
        # which is exactly why /api/subtitle has always used a neutral
        # "subs_<i>_<ts>.ass". Deriving it from the stem silently cost captions
        # on every apostrophe title until 29-jul-2026.
        #
        # The OUTPUT name still carries the stem, and must: the modal's
        # walk-back and _canonical_clip_file reconstruct the clean original
        # from it. That one is only ever passed as an argv element, never
        # inside a filter string, so quoting never applies to it.
        # Unique per clip, not just per second: clips render in parallel
        # (CLIP_WORKERS), so a bare timestamp would collide and let one clip
        # burn another's captions.
        ass_path = os.path.join(
            output_dir, f"autosubs_{generation_id}_{uuid.uuid4().hex[:8]}.ass")
        out_path = os.path.join(output_dir, f"subtitled_{generation_id}_{stem}")

        if split_ranges is None:
            import layout_ranges as _layouts
            split_ranges = _layouts.split_ranges(_layouts.read(clip_path))
        if not _subs.generate_ass(
                transcript, clip_start, clip_end, ass_path,
                split_ranges=split_ranges,
                max_chars=style["max_chars"], max_duration=style["max_duration"],
                alignment=style["alignment"], fontsize=style["font_size"],
                font_name=style["font_name"], font_color=style["font_color"],
                border_color=style["border_color"], border_width=style["border_width"],
                highlight_color=style["highlight_color"], effect=style["effect"],
                base_opacity=style["base_opacity"], uppercase=style["uppercase"],
                shadow=style.get("shadow", 0), reveal=style.get("reveal", False),
                emphasis_color=style.get("emphasis_color")):
            print("   ℹ️ No words in range — clip ships without captions.")
            return None

        if plan_only:
            vf = _subs.subtitles_filter(
                ass_path, alignment=style["alignment"], fontsize=style["font_size"],
                font_name=style["font_name"], font_color=style["font_color"],
                border_color=style["border_color"], border_width=style["border_width"])
            return vf, generation_id, ass_path
        marked = None
        if mark and os.path.exists(watermark_logo_path()):
            import watermarked
            marked = (watermark_logo_path(), watermark_filter,
                      os.path.join(output_dir, watermarked.marked_name(out_path)))
        try:
            _subs.burn_subtitles(
                clip_path, ass_path, out_path,
                alignment=style["alignment"], fontsize=style["font_size"],
                font_name=style["font_name"], font_color=style["font_color"],
                border_color=style["border_color"], border_width=style["border_width"],
                mark=marked, clean=not (marked and clean_twin.lazy()))
        except Exception:
            if marked and os.path.exists(marked[2]):
                os.remove(marked[2])  # never serve a half-written wm_ copy
            raise
        print(f"   💬 Captions burned: {os.path.basename(out_path)}")
        return out_path
    except Exception as e:
        print(f"   ⚠️ Auto-captions failed ({type(e).__name__}: {e}) — "
              f"delivering the clip without them.")
        return None


def hook_settings(clip, *, has_captions, layout_ranges=None):
    """(text, style, seconds, config, place) of a clip's automatic hook: the
    look, how long it shows, the config kept in ``clip["auto_hook"]`` and the
    placement arguments of hooks.add_hook_to_video. One place, so the hook
    burned on its own and the hook laid in the single-pass render
    (single_pass.py) are the same hook. ``layout_ranges`` defaults to the
    clip's own."""
    from hook_design import generation_config
    from hooks import HOOK_SIZE_SCALE, HOOK_STYLES
    text = (clip.get('viral_hook_text') or '').strip()
    ranges = clip.get('layout_ranges') if layout_ranges is None else layout_ranges
    style = os.environ.get("AUTO_HOOK_STYLE", "pill")
    try:
        seconds = float(os.environ.get("AUTO_HOOK_SECONDS", "5"))
    except ValueError:
        seconds = 5.0
    profile = generation_config(os.environ.get("AUTO_HOOK_DESIGN_JSON"))
    if profile:
        style = profile["style"]
    if style not in HOOK_STYLES:
        style = "pill"
    # "auto": off the speaker's face and off the captions (hook_placement);
    # the layout ranges say where the captions sit (the seam on SPLIT).
    config = {"text": text, "style": style, "position": "auto",
              "duration_seconds": seconds}
    if profile:
        config.update(profile)
    place = {"position": "auto", "layout_ranges": ranges, "has_captions": has_captions}
    if profile:
        place.update(position=profile["position"], font=profile["font"],
                     font_scale=HOOK_SIZE_SCALE[profile["size"]], design=profile["design"])
    if framing.resolve(clip.get('framing_method')) != "legacy" or any(
        span.get("layout") in ("gameplay", "stack") for span in ranges or []
    ):
        place["face_aware"] = False
    if place["position"] == "auto" and any(
            span.get("layout") == "stack" for span in ranges or []):
        # Streamer stack: the title bar sits on the seam between the
        # facecam and the gameplay, over neither the face nor the action.
        place["position"] = "seam"
    return text, style, seconds, config, place


def auto_hook_clip(clip_path, clip, captions=None, mark=False):
    """Burn the clip's Gemini hook text as a DERIVED file (AUTO_HOOK=1).

    Writes ``hooked_<ts>_<clip filename>`` next to the canonical clip, exactly
    like captions write ``subtitled_<ts>_...``: the canonical stays clean, so
    the hook can later be replaced or removed by walking the prefix back
    (app.py `_strip_burned_hook`). Captions are then burned ON TOP of the
    hooked file, keeping the "captions are always the last layer" invariant.

    Returns (hooked_path, hook_config), or None when skipped or failed — a
    hook problem must never cost the user the clip itself (same fail-open
    contract as auto_caption_clip).

    ``captions`` = (vf, generation_id, ass) from auto_caption_clip(plan_only=True):
    the captioned ``subtitled_<id>_hooked_...`` file is written by the same
    ffmpeg, from the same decode, and its path lands in hook_config under
    "_captioned" (popped by the caller). If that combined pass fails, the hook
    is burned alone and the caller captions the way it always did.

    ``mark`` (free plan, only with ``captions``): the same ffmpeg also writes
    the served ``wm_`` copy of the captioned file, so mark_delivery finds it
    made instead of decoding the captioned file again for its own pass."""
    text = (clip.get('viral_hook_text') or '').strip()
    if not text:
        return None
    try:
        from hooks import add_hook_to_video
        text, style, seconds, config, place = hook_settings(clip, has_captions=bool(captions))
        output_dir = os.path.dirname(clip_path)
        out_path = os.path.join(
            output_dir, f"hooked_{int(time.time())}_{os.path.basename(clip_path)}")

        def note(result):
            if isinstance(result, dict) and result.get("y") is not None:
                config["y"] = result["y"]

        if captions:
            vf, generation_id, ass_path = captions
            captioned = os.path.join(
                output_dir, f"subtitled_{generation_id}_{os.path.basename(out_path)}")
            marked = None
            if mark and os.path.exists(watermark_logo_path()):
                import watermarked
                marked = (watermark_logo_path(), watermark_filter,
                          os.path.join(output_dir, watermarked.marked_name(captioned)))
            try:
                note(add_hook_to_video(clip_path, text, out_path, duration=seconds,
                                       style=style, also=(vf, captioned, ass_path), mark=marked,
                                       clean=not (marked and clean_twin.lazy()), **place))
                print(f"   🪝 Hook + 💬 captions burned in one pass ({style}, {seconds:g}s): {text}")
                return out_path, {**config, "_captioned": captioned}
            except Exception as e:
                # The job log truncates long lines, so name the exit code and the
                # last non-progress stderr lines first, not the whole argv.
                detail = type(e).__name__
                if isinstance(e, subprocess.CalledProcessError):
                    tail = [l for l in (e.stderr or b"").decode(errors="replace").splitlines()
                            if l.strip() and not l.lstrip().startswith("frame=")][-3:]
                    detail = f"exit {e.returncode}: {' | '.join(tail)[-300:]}"
                print(f"   ⚠️ Combined hook+captions pass failed ({detail}) — "
                      f"burning them one at a time.")
                # Never leave a half-written subtitled_ (or wm_ copy) behind.
                for leftover in (captioned, marked[2] if marked else None):
                    if leftover and os.path.exists(leftover):
                        os.remove(leftover)
        note(add_hook_to_video(clip_path, text, out_path, duration=seconds,
                               style=style, **place))
        print(f"   🪝 Hook burned ({style}, {seconds:g}s): {text}")
        return out_path, config
    except Exception as e:
        print(f"   ⚠️ Auto-hook failed ({type(e).__name__}: {e}) — "
              f"delivering the clip without it.")
        return None


def pro_clip(clip_path, clip, transcript):
    """Pro mode for a freshly framed clip (pro_mode.py, PRO_MODE).

    Always records whether the clip is the kind pro mode fits
    (``clip['pro_suggested']``, a keyframe face check: the dashboard offers
    the switch on those). With PRO_MODE=auto it also renders it, and returns
    (pro clean path, clip-relative transcript, 0.0, duration) for the hook and
    the captions to go on that file instead; None otherwise. A busy host or a
    failed render ships the clip as it is: pro mode must never cost a clip."""
    if framing.resolve(clip.get('framing_method')) != "legacy":
        clip['pro_suggested'] = False
        return None
    import pro_mode
    if pro_mode.mode() == "off":
        return None
    clip['pro_suggested'] = pro_mode.suggested(clip_path, clip.get('layout_ranges'))
    if pro_mode.mode() != "auto" or not clip['pro_suggested']:
        return None
    try:
        wait = float(os.environ.get("PRO_JOB_WAIT_SECONDS", "120"))
    except ValueError:
        wait = 120.0
    import subtitles as _subs
    hook_seconds = 0.0
    if os.environ.get("AUTO_HOOK") == "1" and (clip.get('viral_hook_text') or '').strip():
        try:
            hook_seconds = float(os.environ.get("AUTO_HOOK_SECONDS", "5"))
        except ValueError:
            hook_seconds = 5.0
    try:
        out_name, updates = pro_mode.convert(
            clip_path, os.path.basename(clip_path), clip, transcript, wait=wait,
            api_key=os.getenv("GEMINI_API_KEY"), hook_seconds=hook_seconds,
            caption_style=_subs.CAPTION_PRESETS["cine"])
    except Exception as e:
        print(f"   ℹ️ Pro mode skipped ({type(e).__name__}: {e}) — clip ships as it is.")
        return None
    clip.update(updates)
    import recut
    segments = updates['recipe']['segments']
    print(f"   ✨ Pro mode: {len(segments)} stretch(es), "
          f"{recut.total_duration(segments):.1f}s")
    return (os.path.join(os.path.dirname(clip_path), out_name),
            recut.virtual_transcript(transcript, segments),
            0.0, recut.total_duration(segments))


def trim_subtitle_band(input_video, band):
    """Copy of a cut clip without the source's burned-in subtitle band.

    Returns the new path, or ``input_video`` unchanged when there is nothing to
    trim or the encode fails (two layers of text beat no clip). The caller
    deletes the copy. See burned_subtitles.py.
    """
    if not band:
        return input_video
    import burned_subtitles
    root, ext = os.path.splitext(input_video)
    out = f"{root}_nosubs{ext or '.mp4'}"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", input_video,
             "-vf", burned_subtitles.crop_filter(band),
             *video_encode_args(QUALITY_FAST), "-c:a", "copy", out],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            timeout=1800)
        return out
    except (subprocess.SubprocessError, OSError) as e:
        print(f"   ⚠️ Could not trim the source subtitles ({e}) — rendering as is.")
        return input_video


def render_clip(input_video, final_output_video, output_format="auto",
                force_strategy=None, crop_overrides=None, watermark=False,
                subtitle_band=None, framing_method=None, output_size=None, panel_layout=None):
    """Route a cut clip through the right renderer for the chosen output format.
    vertical/auto -> 9:16 reframe, square -> 1:1 reframe, horizontal -> keep.
    ``force_strategy`` (e.g. 'WIDE'/'TRACK') pins every scene's layout — the
    clip editor's whole-clip framing override. ``crop_overrides`` positions
    individual scenes by hand (the per-scene reframing editor) and wins over
    ``force_strategy`` for the scenes it names.
    ``watermark`` burns the free-plan mark into the result: inside the reframe
    encode on the v2 path, as a separate pass (apply_watermark) otherwise.
    ``subtitle_band`` (the job metadata's ``source_subtitle_band``) trims the
    source's own burned-in subtitles off the bottom first, so our captions are
    the only text layer. Every render from the source passes it: the job, the
    recut and the editor's re-render.
    ``framing_method`` selects the face-model-free or legacy camera."""
    if panel_layout is not None:
        from reframe_v2 import render_portable_layout

        if output_format == "horizontal":
            raise ValueError("Two-panel layouts need vertical or square output.")
        aspect = 1.0 if output_format == "square" else ASPECT_RATIO
        ok = render_portable_layout(input_video, final_output_video, aspect, panel_layout, output_size=output_size)
        if ok and watermark:
            apply_watermark(final_output_video)
        return ok
    preserve_picture = (framing.gameplay_like(framing_method)
                        or force_strategy in ("GAMEPLAY", "INSET"))
    trimmed = trim_subtitle_band(input_video, None if preserve_picture else subtitle_band)
    try:
        return _render_clip(trimmed, final_output_video, output_format,
                            force_strategy, crop_overrides, watermark, framing_method, output_size)
    finally:
        if trimmed != input_video and os.path.exists(trimmed):
            os.remove(trimmed)


def _render_clip(input_video, final_output_video, output_format,
                 force_strategy, crop_overrides, watermark, framing_method=None, output_size=None):
    if output_format == "horizontal":
        if output_size:
            from reframe_v2 import render_landscape_range
            from transcribe_backends import media_seconds

            duration = media_seconds(input_video)
            if not duration:
                raise RuntimeError("The source duration could not be read.")
            ok = render_landscape_range(input_video, final_output_video, 0, duration, output_size=output_size)
        else:
            ok = finalize_clip_passthrough(input_video, final_output_video)
        if ok and watermark:
            apply_watermark(final_output_video)
        return ok
    aspect = 1.0 if output_format == "square" else ASPECT_RATIO
    return process_video_to_vertical(input_video, final_output_video, aspect_ratio=aspect,
                                     force_strategy=force_strategy,
                                     crop_overrides=crop_overrides,
                                     watermark=watermark, framing_method=framing_method,
                                     output_size=output_size)


# Watermark geometry, as fractions of the clip width/height.
#
# Vertical placement is the whole point: the top and bottom strips of a 9:16
# clip are either black bars or blurred filler (GENERAL layout), so a mark up
# there is cropped away without touching a single pixel of real footage. At 40%
# of the height it sits inside the content band — a 16:9 source letterboxed
# into 9:16 spans roughly 34%-66% — so removing the mark means cutting into the
# picture. Left-aligned, like OpusClip's.
WATERMARK_WIDTH_RATIO = 0.30
WATERMARK_MARGIN_RATIO = 0.05
WATERMARK_Y_RATIO = 0.40
WATERMARK_OPACITY = 0.85


def watermark_logo_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "assets", "watermark.png")


def watermark_filter(vw, vh, video="[0:v]", logo="[1:v]", out=""):
    """filter_complex chain overlaying the logo input on a vw x vh video."""
    wm_w = max(80, int(vw * WATERMARK_WIDTH_RATIO))
    x = int(vw * WATERMARK_MARGIN_RATIO)
    y = int(vh * WATERMARK_Y_RATIO)
    return (
        f"{logo}scale={wm_w}:-1,format=rgba,"
        f"colorchannelmixer=aa={WATERMARK_OPACITY}[wm];"
        f"{video}[wm]overlay=x={x}:y={y}{out}"
    )


def apply_watermark(video_path, output_path=None):
    """Burn the OpenShorts watermark into a finished clip (free plan).

    One re-encode pass over the final file so every output format (TRACK,
    GENERAL, horizontal passthrough) gets the mark. In place by default; with
    ``output_path`` the source stays untouched and the marked copy is written
    there, which is how the pipeline keeps the clean file next to the served
    one (see ``mark_delivery``).
    """
    logo_path = watermark_logo_path()
    if not os.path.exists(logo_path):
        print(f"   ⚠️ Watermark asset missing ({logo_path}); clip kept unmarked.")
        return False

    # Scale the lockup from the clip's real width: overlay can't read the other
    # input's size, and computing it here avoids the deprecated scale2ref.
    try:
        probe = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", video_path],
            stderr=subprocess.STDOUT, timeout=60,
        ).decode().strip().split("x")
        vw, vh = int(probe[0]), int(probe[1])
    except Exception as e:
        print(f"   ⚠️ Could not probe clip for watermark ({e}); clip kept unmarked.")
        return False

    filt = watermark_filter(vw, vh)
    tmp_path = (output_path or video_path) + ".wm.mp4"
    cmd = ["ffmpeg", "-y", "-i", video_path, "-i", logo_path,
           "-filter_complex", filt,
           *video_encode_args(QUALITY), "-c:a", "copy", *METADATA_SCRUB,
           "-movflags", "+faststart", tmp_path]
    result = gpu_decode.run(
        lambda on_gpu: gpu_decode.on_card(cmd, video_path) if on_gpu else cmd,
        lambda c: subprocess.run(c, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                 timeout=1800),
        ok=lambda r: r.returncode == 0 and os.path.exists(tmp_path),
        path=video_path)
    if result.returncode == 0 and os.path.exists(tmp_path):
        os.replace(tmp_path, output_path or video_path)
        return True
    err = (result.stderr or b"").decode(errors="ignore")[-300:]
    print(f"   ⚠️ Watermark pass failed (clip kept unmarked): {err}")
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    return False


def mark_delivery(final_path, marker=None):
    """The free-plan copy of a finished clip to serve: ``wm_<final>`` next to it.

    The clean ``final_path`` is left as it is. That is the whole point: an
    upgrade re-points the clip at the clean twin instead of re-running the
    job (``watermarked`` module). An existing copy is reused, so re-choosing
    a file the user already had (captions off, hook off) costs no encode.

    Returns the marked path, or ``final_path`` itself when the copy could not
    be made: the mark must never cost the user the clip (same fail-open rule
    apply_watermark has always had).
    """
    import watermarked
    out_path = os.path.join(os.path.dirname(final_path),
                            watermarked.marked_name(final_path))
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return out_path
    ok = (marker or apply_watermark)(final_path, out_path)
    if ok and os.path.exists(out_path):
        return out_path
    # Still the wm_ name: the /videos guard refuses the clean deliverables of
    # a free job, so serving the clean name here would be a clip the user
    # cannot play. The copy simply carries no mark.
    print(f"   ⚠️ Serving {os.path.basename(final_path)} unmarked (copy).")
    try:
        shutil.copyfile(final_path, out_path)
        return out_path
    except OSError:
        return final_path


def process_video_to_vertical(input_video, final_output_video, aspect_ratio=ASPECT_RATIO,
                              force_strategy=None, crop_overrides=None, watermark=False,
                              framing_method=None, output_size=None):
    """Reframe a video using the requested visual or speaker-based camera.

    aspect_ratio: width/height of the output (9/16 vertical, 1.0 square).
    force_strategy / crop_overrides pin layouts and scene crops by hand (v2
    engine only — the v1 loop below has no layout concept beyond its own
    classifier).
    """
    method = "sports" if force_strategy == "SPORTS" else framing.resolve(framing_method)
    if (method == "streamer" and aspect_ratio < 1.0 and not force_strategy
            and not crop_overrides and not watermark):
        # The editor's re-render of a streamer clip keeps the facecam stack
        # (layout only: the cold open and effects were the first render's).
        try:
            import viral_edit
            from transcribe_backends import media_seconds
            seconds = media_seconds(input_video)
            if seconds:
                viral_edit.render(input_video, final_output_video, aspect=aspect_ratio, start=0.0,
                                  end=seconds, layout="streamer",
                                  settings={k: False for k in viral_edit.options()}, output_size=output_size)
                return True
        except Exception as e:
            print(f"   ⚠️ Streamer layout failed ({type(e).__name__}); using the gameplay layout.")
        method = "gameplay"
        framing_method = "gameplay"
    if output_size or method != "legacy" or os.environ.get("REFRAME_ENGINE", "v2").strip().lower() != "v1":
        try:
            import reframe_v2
            t0 = time.time()
            result = reframe_v2.render(input_video, final_output_video, aspect_ratio,
                                       force_strategy=force_strategy,
                                       crop_overrides=crop_overrides,
                                       watermark=watermark, framing_method=method, output_size=output_size)
            print(f"   ⏱️ Reframe v2 total: {time.time() - t0:.1f}s")
            return result
        except Exception as e:
            # Only v2 honours hand-framed scenes and forced layouts. Falling
            # through to v1 would quietly return an automatically framed clip,
            # and the user would see their correction vanish with no reason
            # given — so surface the failure instead of discarding their input.
            if crop_overrides or force_strategy:
                raise RuntimeError(
                    f"manual framing needs the v2 reframe engine, which failed "
                    f"({type(e).__name__}: {e})") from e
            if output_size or method != "legacy":
                if method == "fit":
                    raise
                print(f"   ⚠️ Reframe v2 failed using {method} ({type(e).__name__}: {e}); "
                      "retrying with full-frame fit")
                return reframe_v2.render(input_video, final_output_video, aspect_ratio,
                                         watermark=watermark, framing_method="fit", output_size=output_size)
            print(f"   ⚠️ Reframe v2 failed ({type(e).__name__}: {e}) — "
                  f"falling back to v1 frame loop")

    # The v1 loop stages its work next to the final file: a silent video track
    # first, then the source audio, muxed together at the end.
    stem = os.path.splitext(final_output_video)[0]
    silent_video_path = stem + ".v1video.mp4"
    audio_track_path = stem + ".v1audio.aac"
    for stale in (silent_video_path, audio_track_path, final_output_video):
        # isfile, not exists: a caller that hands us a directory should not
        # take an EACCES here, and must never have it deleted either.
        if os.path.isfile(stale):
            os.remove(stale)

    print(f"🎬 Processing clip: {input_video}")
    print("   Step 1: Detecting scenes...")
    scenes, fps = detect_scenes(input_video)
    
    if not scenes:
        # Scene detection found nothing: treat the whole video as one scene.
        print("   ❌ No scenes were detected. Using full video as one scene.")
        probe = cv2.VideoCapture(input_video)
        span = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
        probe.release()
        from scenedetect import FrameTimecode
        scenes = [(FrameTimecode(0, fps), FrameTimecode(span, fps))]

    print(f"   ✅ Found {len(scenes)} scenes.")

    print("\n   🧠 Step 2: Preparing Active Tracking...")
    original_width, original_height = get_video_resolution(input_video)
    
    # Same delivery floor as the v2 engine — a fallback render is still the clip
    # the user posts, so it must not ship sub-HD. The frame loop below already
    # resizes every cropped frame to these dims, so nothing else changes.
    from reframe_v2 import delivery_size
    OUTPUT_WIDTH, OUTPUT_HEIGHT = delivery_size(original_width, original_height,
                                                aspect_ratio)

    # Initialize Cameraman
    cameraman = SmoothedCameraman(OUTPUT_WIDTH, OUTPUT_HEIGHT, original_width, original_height, aspect_ratio=aspect_ratio)
    
    # --- New Strategy: Per-Scene Analysis ---
    print("\n   🤖 Step 3: Analyzing Scenes for Strategy (Single vs Group)...")
    scene_strategies = analyze_scenes_strategy(input_video, scenes)
    # scene_strategies is a list of 'TRACK' or 'General' corresponding to scenes
    
    print("\n   ✂️ Step 4: Processing video frames...")
    
    # Raw BGR frames stream down a pipe into ffmpeg, which encodes the silent
    # video track; the audio is muxed back in afterwards.
    encoder = subprocess.Popen(
        ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-nostats',
         '-f', 'rawvideo', '-pix_fmt', 'bgr24',
         '-video_size', f'{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}',
         '-framerate', str(fps), '-i', 'pipe:0',
         *video_encode_args(QUALITY_FAST), '-an', silent_video_path],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    reader = cv2.VideoCapture(input_video)
    frame_total = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
    
    frame_number = 0
    current_scene_index = 0
    
    # Pre-calculate scene boundaries
    scene_boundaries = []
    for s_start, s_end in scenes:
        scene_boundaries.append((s_start.get_frames(), s_end.get_frames()))

    # Global tracker for single-person shots
    speaker_tracker = SpeakerTracker(cooldown_frames=30)

    # Per-stage wall time (server-side diagnostics; hidden from cloud logs).
    stage_seconds = {'detect': 0.0, 'write': 0.0}
    loop_started = time.time()

    try:
        with tqdm(total=frame_total, desc="   Processing", file=sys.stdout) as pbar:
            while reader.isOpened():
                ret, frame = reader.read()
                if not ret:
                    break

                # Update Scene Index
                if current_scene_index < len(scene_boundaries):
                    start_f, end_f = scene_boundaries[current_scene_index]
                    if frame_number >= end_f and current_scene_index < len(scene_boundaries) - 1:
                        current_scene_index += 1
            
                # Determine Strategy for current frame based on scene
                current_strategy = scene_strategies[current_scene_index] if current_scene_index < len(scene_strategies) else 'TRACK'
            
                # Apply Strategy
                if current_strategy == 'GENERAL':
                    # "Plano General" -> Blur Background + Fit Width
                    output_frame = create_general_frame(frame, OUTPUT_WIDTH, OUTPUT_HEIGHT)
                
                    # Reset cameraman/tracker so they don't drift while inactive
                    cameraman.current_center_x = original_width / 2
                    cameraman.target_center_x = original_width / 2
                
                else:
                    # "Single Speaker" -> Track & Crop

                    # Detect every Nth frame for performance (cameraman smooths in
                    # between); the much heavier YOLO fallback gets its own stride.
                    # Snap camera on scene change to avoid panning from previous scene position
                    is_scene_start = (frame_number == scene_boundaries[current_scene_index][0])
                    if is_scene_start and SCENE_CUT_RESET:
                        speaker_tracker.reset()
                        cameraman.begin_scene()

                    # Always detect on a cut, whatever the stride: the new shot's
                    # subject has to be found before the first frame is framed.
                    if frame_number % DETECT_STRIDE == 0 or (is_scene_start and SCENE_CUT_RESET):
                        t_det = time.time()
                        candidates = detect_face_candidates(frame)
                        target_box = speaker_tracker.get_target(candidates, frame_number, original_width)
                        if target_box:
                            cameraman.update_target(target_box)
                        elif frame_number % YOLO_FALLBACK_STRIDE == 0 or (is_scene_start and SCENE_CUT_RESET):
                            person_box = detect_person_yolo(frame)
                            if person_box:
                                cameraman.update_target(person_box)
                        stage_seconds['detect'] += time.time() - t_det

                    x1, y1, x2, y2 = cameraman.get_crop_box(force_snap=is_scene_start)

                    # Crop
                    if y2 > y1 and x2 > x1:
                        cropped = frame[y1:y2, x1:x2]
                        output_frame = cv2.resize(cropped, (OUTPUT_WIDTH, OUTPUT_HEIGHT), interpolation=cv2.INTER_LINEAR)
                    else:
                        output_frame = cv2.resize(frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT), interpolation=cv2.INTER_LINEAR)

                t_wr = time.time()
                encoder.stdin.write(output_frame.tobytes())
                stage_seconds['write'] += time.time() - t_wr
                frame_number += 1
                pbar.update(1)
    
        loop_total = time.time() - loop_started
        other = loop_total - stage_seconds['detect'] - stage_seconds['write']
        print(f"\n   ⏱️ Frame loop: {loop_total:.1f}s total — "
              f"detect {stage_seconds['detect']:.1f}s, "
              f"encode-wait {stage_seconds['write']:.1f}s, "
              f"decode+render {other:.1f}s ({frame_number} frames)")

        encoder.stdin.close()
        encode_log = encoder.stderr.read().decode()
        encoder.wait()
    finally:
        if encoder.poll() is None:
            # The loop raised before the clean shutdown above: the encoder
            # is still blocked on a pipe that will never close now. Kill it
            # rather than leak a process, and always hand the decoder back.
            encoder.kill()
            with contextlib.suppress(Exception):
                encoder.wait(timeout=10)
        reader.release()

    if encoder.returncode != 0:
        print("\n   ❌ FFmpeg frame processing failed.")
        print("   Stderr:", encode_log)
        return False

    print("\n   🔊 Step 5: Extracting audio...")
    try:
        subprocess.run(
            ['ffmpeg', '-y', '-i', input_video, '-vn', '-c:a', 'copy', audio_track_path],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError:
        print("\n   ❌ Audio extraction failed (maybe no audio?). Proceeding without audio.")

    print("\n   ✨ Step 6: Merging...")
    mux = ['ffmpeg', '-y', '-i', silent_video_path]
    if os.path.exists(audio_track_path):
        mux += ['-i', audio_track_path]
    mux += ['-c', 'copy', *METADATA_SCRUB, '-movflags', '+faststart', final_output_video]
    try:
        subprocess.run(mux, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        print(f"   ✅ Clip saved to {final_output_video}")
    except subprocess.CalledProcessError as e:
        print("\n   ❌ Final merge failed.")
        print("   Stderr:", e.stderr.decode())
        return False

    for leftover in (silent_video_path, audio_track_path):
        if os.path.exists(leftover):
            os.remove(leftover)

    if watermark:
        apply_watermark(final_output_video)
    return True

# --- Transcript checkpoint (survive a redeploy without paying twice) ---------
# A job interrupted by a container restart is re-run from its resume manifest
# (app.py) with the SAME output directory. Transcription is the slow, paid part
# of the pipeline that ran before the interruption, so the finished transcript
# is left in the job directory and picked up by the re-run instead of
# transcribing again. Same shape and same validation as --transcript.
TRANSCRIPT_CHECKPOINT = ".transcript_checkpoint.json"


def _checkpoint_source_key(input_video, duration):
    """What ties a checkpoint to ONE source. Not the path: a resumed cloud job
    re-downloads to the same name, and the CLI may be pointed at a different
    file in a directory where an earlier run died. Name plus duration is what
    both the server and a careful CLI user keep stable across the two runs."""
    return {"name": os.path.basename(input_video), "duration": round(float(duration), 1)}


def save_transcript_checkpoint(output_dir, transcript, input_video, duration):
    """Best effort: a failure here must never fail the job."""
    try:
        payload = {"source": _checkpoint_source_key(input_video, duration),
                   "transcript": transcript}
        write_json_atomic(os.path.join(output_dir, TRANSCRIPT_CHECKPOINT), payload)
    except Exception as e:
        print(f"⚠️ Could not save transcript checkpoint: {e}")


def load_transcript_checkpoint(output_dir, input_video, duration):
    """The transcript an interrupted run left behind for THIS source, or None.

    A checkpoint for a different source (a CLI run that died, then a new video
    processed in the same directory) is ignored, not reused."""
    path = os.path.join(output_dir, TRANSCRIPT_CHECKPOINT)
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            payload = json.load(f)
        source = payload.get("source") or {}
        expected = _checkpoint_source_key(input_video, duration)
        if source.get("name") != expected["name"] \
                or abs(float(source.get("duration", -1)) - expected["duration"]) > 0.5:
            print("⏭️ Transcript checkpoint belongs to another source — ignoring it.")
            return None
        transcript = payload.get("transcript") or {}
        if not transcript.get("segments"):
            raise ValueError("checkpoint has no segments")
        return transcript
    except Exception as e:
        print(f"⚠️ Ignoring unusable transcript checkpoint ({e}).")
        return None


def prepare_transcript(input_video, output_dir, url, mode, audio_language=None):
    """``--prepare-only``: leave this source's transcript as the job's
    checkpoint, so the run that renders it (a remote worker with no GPU, or
    the retry on this host) reuses it instead of transcribing.

    ``mode`` "cache": only what the download cache already holds for this very
    source. "1": otherwise transcribe here, on this host's card, inside the
    same host-wide slot as any job, and only if one frees up within
    ``PREPARE_TRANSCRIPT_WAIT`` seconds (45): this host's own jobs need those
    slots too, so when they are busy the renderer transcribes for itself.
    Best effort: without a checkpoint the renderer transcribes as it always
    did."""
    try:
        cap = cv2.VideoCapture(input_video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        duration = frame_count / fps
        if load_transcript_checkpoint(output_dir, input_video, duration) is not None:
            return True
        transcript, from_cache = None, False
        if url:
            import source_cache
            transcript = source_cache.fetch_transcript(url, duration, audio_language=audio_language)
            from_cache = transcript is not None
        if transcript is None and mode == "1":
            from transcribe_backends import NoAudioError, GpuUnavailable, require_gpu
            # Here only on the card: on the CPU the renderer does it better.
            require_gpu()
            try:
                wait = float(os.environ.get("PREPARE_TRANSCRIPT_WAIT", "") or 45)
            except ValueError:
                wait = 45.0
            try:
                transcript = transcribe_video(input_video, slot_timeout=max(0.0, wait))
            except NoAudioError:
                return False
            except TimeoutError:
                print("⏭️ No free transcription slot here: the renderer transcribes.")
                return False
            except GpuUnavailable as e:
                print(f"⏭️ Not transcribing here off the GPU ({e}): the renderer transcribes.")
                return False
        if transcript is None or not transcript.get("segments"):
            return False
        save_transcript_checkpoint(output_dir, transcript, input_video, duration)
        if url and not from_cache:
            import source_cache
            source_cache.store_transcript(url, duration, transcript, input_video, audio_language=audio_language)
        return True
    except Exception as e:
        print(f"⚠️ Transcript not prepared ({type(e).__name__}: {e}).")
        return False


def prepare_scenes(input_video, output_dir):
    """``--prepare-only``: TransNetV2 over the whole source, on this host's
    card only and inside one of ``SCENE_HOST_SLOTS`` (2) host slots of its own
    (``PREPARE_SCENES_WAIT`` seconds at most, 30), its per-frame probabilities left in the job directory for the
    worker that renders the clips (scene_detection.use_prepared). Off the card,
    without a slot or past ``PREPARE_SCENES_MAX_MINUTES`` (45) it does
    nothing: the worker runs the network on each clip as it always did. Best
    effort."""
    try:
        import torch
        import scene_detection
        if not torch.cuda.is_available():
            return False
        if os.environ.get("SCENE_ENGINE", "transnetv2").strip().lower() == "pyscenedetect":
            return False
        cap = cv2.VideoCapture(input_video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        duration = frame_count / fps if fps else 0
        try:
            max_minutes = float(os.environ.get("PREPARE_SCENES_MAX_MINUTES", "") or 45)
        except ValueError:
            max_minutes = 45.0
        if not duration or duration > max_minutes * 60:
            return False
        try:
            wait = float(os.environ.get("PREPARE_SCENES_WAIT", "") or 30)
        except ValueError:
            wait = 30.0
        from transcribe_backends import host_asr_slot, ASR_LOCK_DIR
        try:
            slots = int(os.environ.get("SCENE_HOST_SLOTS", "") or 2)
        except ValueError:
            slots = 2
        t0 = time.time()
        # Inside one of the host's scene slots, a pool of its own: twenty
        # prepares each opening a CUDA context at once is what filled the card
        # on 18-nov-2026, and sharing the transcription slots made the
        # transcripts wait behind the scenes (19-nov-2026).
        try:
            with host_asr_slot(slots=max(1, slots), timeout=max(0.0, wait),
                               lock_dir=os.path.join(ASR_LOCK_DIR, ".scene-gpu")):
                probs, src_fps = scene_detection.source_probabilities(input_video)
        except TimeoutError:
            print("⏭️ No free GPU slot here: the worker detects the scenes itself.")
            return False
        if not len(probs) or len(probs) > scene_detection.MAX_PREPARED_FRAMES:
            return False
        payload = scene_detection.scenes_payload(input_video, duration, probs, src_fps)
        tmp = os.path.join(output_dir, scene_detection.SCENES_CHECKPOINT + ".tmp")
        with open(tmp, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, os.path.join(output_dir, scene_detection.SCENES_CHECKPOINT))
        print(f"🎬 Scene probabilities prepared ({len(probs)} frames, "
              f"{time.time() - t0:.1f}s).")
        return True
    except Exception as e:
        print(f"⚠️ Scenes not prepared ({type(e).__name__}: {e}).")
        return False


def clear_transcript_checkpoint(output_dir):
    try:
        os.remove(os.path.join(output_dir, TRANSCRIPT_CHECKPOINT))
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"⚠️ Could not remove transcript checkpoint: {e}")


CLIP_RETRY_PAUSE_SECONDS = float(os.environ.get("CLIP_RETRY_PAUSE_SECONDS", "10"))


def clip_render_order(shorts):
    """Indices of ``shorts`` best-first by ``predicted_score`` (ties and
    unscored clips keep their original order, after the scored ones)."""
    def score(i):
        try:
            return float(shorts[i].get("predicted_score"))
        except (TypeError, ValueError, AttributeError):
            return float("-inf")
    return sorted(range(len(shorts)), key=lambda i: (-score(i), i))


def _free_gpu_cache():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _asr_identity():
    """Everything that decides a transcript besides the audio: the backend,
    its model and precision, the language probe and the decoding parameters."""
    from subtitles import DEFAULT_WHISPER_MODEL, WHISPER_TRANSCRIBE_PARAMS
    import transcribe_backends
    names = ("TRANSCRIBE_BACKEND", "WHISPER_MODEL", "WHISPER_DEVICE", "WHISPER_COMPUTE", "WHISPER_CPU_FALLBACK_MODEL",
             "WHISPER_CHUNK_SECONDS", "ASR_LANGUAGE_PROBE", "ASR_LANGUAGE_PROBE_MIN", "ASR_LANGUAGE_PROBE_MODEL")
    identity = {"env": {name: os.environ.get(name, "") for name in names}, "default_model": DEFAULT_WHISPER_MODEL,
                "params": WHISPER_TRANSCRIBE_PARAMS, "parakeet": transcribe_backends.PARAKEET_MODEL_ID}
    # Batched decoding can segment differently. Only when set, so the
    # transcripts already cached under the default stay valid.
    if os.environ.get("WHISPER_BATCH_SIZE", "").strip():
        identity["env"]["WHISPER_BATCH_SIZE"] = os.environ["WHISPER_BATCH_SIZE"].strip()
    return identity


def transcribe_video(video_path, slot_timeout=None):
    """``slot_timeout``: seconds to wait for a host transcription slot before
    giving up with TimeoutError (None waits for as long as it takes)."""
    print("🎙️  Transcribing video...")
    from contextlib import nullcontext
    from transcribe_backends import (transcribe_media, release_models, host_asr_slot,
                                     media_seconds, uses_gpu_for_transcription)

    # The same bytes through the same recogniser with the same settings were
    # transcribed before (another job on this file): reuse it.
    shared = None
    source_digest = ai_cache.digest(video_path) if ai_cache.enabled() else None
    if source_digest:
        shared = ai_cache.key("transcript", source_digest, _asr_identity())
        kept = ai_cache.get("transcript", shared)
        if isinstance(kept, dict) and isinstance(kept.get("segments"), list) and kept.get("language") is not None:
            print(f"   ♻️ Transcript reused from the AI cache ({len(kept['segments'])} segments).")
            return kept

    # At most ASR_HOST_SLOTS jobs transcribe on the GPU at once, host-wide.
    # Inside the slot, the model's VRAM is handed back before the long render
    # phase: a job process used to keep Parakeet (onnxruntime CUDA arena)
    # resident until it exited. Measured in prod on 22-sep-2026, a job three
    # clips into its render still held 5.9 GB of the 20 GB card; eight such
    # jobs filled it and NVENC / TransNetV2 failed with CUDA OOM (30-60% of
    # jobs failing per hour at peak). Nothing after this point transcribes.
    # A long source never takes the last slot (ASR_LONG_SECONDS), and whisper
    # hands the slot back if it falls to the CPU.
    slot = nullcontext()
    if uses_gpu_for_transcription():
        slot = host_asr_slot(timeout=slot_timeout, media_seconds=media_seconds(video_path))
    with slot:
        try:
            transcript = transcribe_media(video_path)
        finally:
            try:
                release_models()
            except Exception as e:
                print(f"⚠️ [ASR] could not release models ({type(e).__name__}: {e})")

    if shared:
        ai_cache.put("transcript", shared, transcript)
    print(f"   Detected language '{transcript['language']}', "
          f"{len(transcript['segments'])} segments")
    for segment in transcript['segments']:
        # Print progress to keep user informed (and prevent timeouts feeling)
        print(f"   [{segment['start']:.2f}s -> {segment['end']:.2f}s] {segment['text']}")

    return transcript

def transcribe_ranges_job(media_path, ranges, *, checkpoint_dir=None, pad=8.0, total=None, max_chunk=None,
                          priority=(), on_piece=None):
    """Focused transcription for the hype engine (stage 2): only ``ranges``
    of the recording, under the same host slot and model release as
    transcribe_video."""
    from contextlib import nullcontext
    from transcribe_backends import (transcribe_ranges, release_models, host_asr_slot,
                                     merge_ranges, uses_gpu_for_transcription)

    covered = sum(hi - lo for lo, hi in merge_ranges(ranges, pad, total))
    slot = nullcontext()
    if uses_gpu_for_transcription():
        slot = host_asr_slot(media_seconds=covered)
    with slot:
        try:
            transcript = transcribe_ranges(media_path, ranges, checkpoint_dir=checkpoint_dir,
                                           pad=pad, total=total, max_chunk=max_chunk, priority=priority, on_piece=on_piece)
        finally:
            try:
                release_models()
            except Exception as e:
                print(f"⚠️ [ASR] could not release models ({type(e).__name__}: {e})")
    print(f"   Detected language '{transcript['language']}', "
          f"{len(transcript['segments'])} segments in the candidate windows")
    return transcript


def _complete_review_transcript(plan, directory, requested, *, audio=None, native=False):
    import livestream

    saved = plan.get("transcript")
    duration = plan["source_duration"]
    gaps = review_transcript.missing(saved, requested, duration, native=native)
    if not gaps:
        return False
    if audio is None:
        audio = livestream.retained_audio(directory, plan.get("deferred"))
    if audio is None:
        raise livestream.DiscoveryUnavailable("The saved discovery audio is unavailable.")
    recovered = transcribe_ranges_job(audio, gaps, checkpoint_dir=directory,
                                      pad=0, total=duration, max_chunk=900)
    plan["transcript"] = review_transcript.merge_transcripts(saved, recovered, duration)
    candidate_review.write(directory, plan)
    return True


_TRANSIENT_STATUS = (429, 500, 502, 503, 504)
_TRANSIENT_WORDS = re.compile(
    r"\b(?:429|500|502|503|504)\b|UNAVAILABLE|RESOURCE_EXHAUSTED|INTERNAL|overloaded|Deadline"
    r"|empty response body|did not contain a JSON object|Failed to parse Gemini JSON response"
    # OpenAI-compatible servers: model still loading, busy, or a small model
    # that skipped a required field this time.
    r"|ConnectError|ReadTimeout|RemoteProtocolError|validation error")


def _is_transient_model_error(code, msg):
    """Worth another attempt? An HTTP status decides alone when there is one: a
    400 is final whatever its text says. Without one, the text decides, with
    status numbers only as whole words: "you requested 9500 tokens" (a context
    overflow) matched '500' and was resent three times in full."""
    if isinstance(code, int) and 100 <= code < 600:
        return code in _TRANSIENT_STATUS
    return bool(_TRANSIENT_WORDS.search(msg or ""))


def _schema_identity(schema):
    """What a cached answer was asked for: the schema's JSON form."""
    try:
        return json.dumps(schema.model_json_schema(), sort_keys=True)
    except Exception:
        return repr(schema)


def ai_cache_cost(model_name):
    """The cost_analysis of an answer taken from ai_cache: nothing charged."""
    return {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "thinking_tokens": 0,
            "input_cost": 0.0, "output_cost": 0.0, "total_cost": 0.0, "model": model_name,
            "provider": "gemini", "price_estimated": False, "from_cache": True}


def ai_usage_refusal():
    import ai_usage
    return ai_usage.BudgetExceeded


def _stage_cache_hit(model_name, prompt, schema, checkpoint=None, cache_key=None):
    """``(parsed, cost)`` of a stage answer kept in ai_cache, or None."""
    import ai_cache
    if not ai_cache.enabled():
        return None
    cache_key = cache_key or ai_cache.key("stage", model_name, prompt, _schema_identity(schema))
    kept = ai_cache.get("stage", cache_key)
    if kept is None:
        return None
    try:
        checked = schema.model_validate(kept).model_dump()
    except Exception as e:
        print(f"⚠️ A cached stage answer no longer fits its schema ({type(e).__name__}); asking again.")
        return None
    return (checked if checkpoint else kept), ai_cache_cost(model_name)


def _run_gemini_stage(client, model_name, prompt, schema, checkpoint=None):
    """One schema-enforced model call with transient-error backoff.
    Returns (parsed_dict, cost_analysis).

    With ``LLM_ROUTE_CLIPS=xai`` (``llm_route``) the call is tried once on
    xAI and, if that gives no valid answer or the spending guard says no,
    answered by the Gemini code below with the same prompt and schema."""
    if not llm_backend.active() and llm_route.wants("clips"):
        # An answer Gemini already gave to this very request (ai_cache) costs
        # nothing: taken before paying xAI for it.
        kept = _stage_cache_hit(model_name, prompt, schema, checkpoint)
        if kept is not None:
            return kept
        # The analysis budget counts the xAI request as well; a Gemini
        # fallback is charged per attempt below like any other call.
        if checkpoint:
            checkpoint.charge(prompt)
        return llm_route.run("clips", prompt, schema,
                             lambda: _model_stage_call(client, model_name, prompt, schema, checkpoint))
    return _model_stage_call(client, model_name, prompt, schema, checkpoint)


def _model_stage_call(client, model_name, prompt, schema, checkpoint=None):
    """Gemini (or, with ``llm_backend.active()``, the OpenAI-compatible
    server; ``client`` is then unused) with the transient-error retries. The
    retry policy is shared because a local server has the same failure
    shapes (connection refused while the model loads, a truncated body,
    a 5xx from a busy vLLM)."""
    use_local = llm_backend.active()
    config = None if use_local else genai_types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema,
    )
    cache_key = None
    if not use_local:
        # The same prompt to the same model on the same schema was answered
        # before (another job on this footage): its answer, not a new charge.
        import ai_cache
        cache_key = ai_cache.key("stage", model_name, prompt, _schema_identity(schema))
        kept = _stage_cache_hit(model_name, prompt, schema, checkpoint, cache_key)
        if kept is not None:
            return kept
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        if checkpoint:
            checkpoint.charge(prompt)
        try:
            if use_local:
                return llm_backend.generate_json(prompt, schema, model=model_name)
            response = client.models.generate_content(model=model_name, contents=prompt, config=config)
            # Policy blocks are deterministic — retrying only burns quota and
            # time, and the user deserves the real reason instead of a generic
            # "empty response" (prod 23-jul: PROHIBITED_CONTENT on every try).
            gemini_worker.raise_if_blocked(response)
            # Parsing lives inside the retry loop on purpose: Gemini sometimes
            # returns 200 with an empty body, which raises here rather than at
            # the call. Retrying that recovered every occurrence seen in prod
            # (22-jul-2026) — the same payload succeeds on the next attempt.
            parsed_obj = getattr(response, "parsed", None)
            if parsed_obj is not None:
                parsed = parsed_obj.model_dump() if hasattr(parsed_obj, "model_dump") else parsed_obj
            else:
                parsed = gemini_worker._parse_json_response_text(
                    gemini_worker._get_response_text(response))
            if checkpoint:
                parsed = schema.model_validate(parsed).model_dump()
            cost = gemini_worker._calculate_cost_analysis(response, model_name)
            if cache_key:
                import ai_cache
                ai_cache.put("stage", cache_key, parsed, cost_usd=ai_cache.cost_of(cost), model=model_name)
            return parsed, cost
        except gemini_worker.GeminiBlockedError:
            raise  # deterministic policy block — never retry
        except ai_usage_refusal():
            raise  # a spending limit: nothing was sent, and nothing will be
        except Exception as e:
            msg = str(e)
            code = getattr(e, "status_code", None) or getattr(e, "code", None)
            transient = _is_transient_model_error(code, msg)
            quota_wait = None
            if not use_local and transient:
                import hype_judge
                try:
                    # A short per-minute limit says how long to wait; a used-up
                    # daily quota cannot succeed today, and two more tries only
                    # spent the analysis budget and half a minute.
                    quota_wait = hype_judge._quota(e)
                except hype_judge.QuotaExhausted:
                    print("⚠️ Gemini quota for today is used up; not retrying.", flush=True)
                    raise e
            if attempt == max_attempts or not transient:
                raise
            import random
            wait = (quota_wait + 1 if quota_wait is not None
                    else 5 * (2 ** (attempt - 1)) + random.uniform(0, 2))
            who = "LLM server" if use_local else "Gemini"
            status = f"HTTP {code}" if isinstance(code, int) else type(e).__name__
            print(f"⚠️ {who} transient error ({status}, attempt {attempt}/{max_attempts}), retrying in {wait:.1f}s.")
            time.sleep(wait)


def _run_stage_split(client, model_name, items, build_prompt, schema, key, costs, label, checkpoint=None):
    """Run a Gemini stage over ``items``; on a policy block, bisect.

    Google's prompt filter (PROHIBITED_CONTENT) fires on some COMBINATIONS of
    transcript windows that pass individually (27-aug-2026: windows 5+6 of a
    software walkthrough blocked 3/3, each alone fine, all three models).
    A block is deterministic for a given prompt, so instead of failing the
    job the batch is split in halves until the offending combination is
    isolated; a single item that still blocks is dropped with a log line.
    Returns the merged list found under ``key`` in each response."""
    if not items:
        return []
    prompt = build_prompt(items)
    try:
        if checkpoint:
            parsed, cost = checkpoint.batch(
                model_name, schema, prompt,
                lambda: _run_gemini_stage(client, model_name, prompt, schema, checkpoint))
        else:
            parsed, cost = _run_gemini_stage(client, model_name, prompt, schema)
        if cost:
            costs.append(cost)
        return list(parsed.get(key) or [])
    except gemini_worker.GeminiBlockedError as e:
        if len(items) == 1:
            print(f"   🚫 {label}: Gemini blocked window {items[0].get('id')} on its own; skipping it ({e})")
            return []
        mid = len(items) // 2
        print(f"   🚫 {label}: Gemini blocked a batch of {len(items)}; retrying as {mid} + {len(items) - mid}")
        return (_run_stage_split(client, model_name, items[:mid], build_prompt, schema, key, costs, label, checkpoint)
                + _run_stage_split(client, model_name, items[mid:], build_prompt, schema, key, costs, label, checkpoint))


def default_clip_workers():
    """6 with a GPU encoder (measured on the GPU host, see below). Without
    one, each clip is a libx264 encode that already uses several cores: six at
    once on an 8-core machine ran no faster than three, used six times the
    memory, and the best clip no longer came out first."""
    try:
        from ffmpeg_utils import nvenc_available
        if nvenc_available():
            return 6
    except Exception:
        pass
    return max(1, min(6, (os.cpu_count() or 4) // 3))


def score_batch_size():
    """Transcript windows per scoring call: ``LLM_SCORE_BATCH`` if set, else
    24 for Gemini (1M context; about 7k tokens a call) and 3 for an
    OpenAI-compatible server. 8 made a five-hour source about 38 serial
    calls, which a free-tier key's per-minute limit turned into minutes of
    waiting; 24 is about 13, and one call ranks more windows side by side."""
    raw = os.environ.get("LLM_SCORE_BATCH", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 3 if llm_backend.active() else 24


def get_viral_clips(transcript_result, video_duration, viewer_clips=None, editorial=False,
                    checkpoint_dir=None, signals=None, avoid_segments=None, pool=None):
    """Two-pass clip selection: score transcript windows, then detail the best.

    Windowing gives even coverage on long videos (a single call over the whole
    transcript clusters picks near the start), and the cheap scoring pass keeps
    the expensive detail reasoning focused on the shortlist. Cuts are snapped to
    word boundaries so clips don't start/end mid-word.

    ``viewer_clips`` (``twitch_signals.viewer_clips_for_job``): stretches the
    stream's own viewers clipped. They are shown to both passes on the windows
    that hold them, and the hottest windows are guaranteed a shortlist slot.

    ``avoid_segments`` (``sponsor_segments.segments_for_job``): SponsorBlock's
    sponsor reads, subscribe reminders, intros.. Mostly-marked windows are not
    scored, the rest carry their marked stretches, and a clip still on one is
    trimmed or dropped before the ``min_clips`` floor. A community highlight
    in there is guaranteed a shortlist slot.

    ``pool``: hand back up to this many clips for a later check to choose from
    (an automatic gaming job). Cutting to the requested count before a check
    that drops some is how "5 clips" used to come back as two.
    """
    language = str(transcript_result.get('language') or 'unknown')
    brief = os.environ.get("CLIP_MOMENT_BRIEF", "")
    guidance = moment_search.prompt_hint(brief) + content_types.prompt_hint(os.environ.get(content_types.OPTION))
    avoid_segments = list(avoid_segments or [])
    if sponsor_segments.avoid_only(avoid_segments):
        guidance += ("\nA window may list \"avoid\" stretches as [start, end, category]: viewers marked "
                     "them as a sponsor read, self-promotion, a like/subscribe reminder, an intro, an "
                     "outro or a preview. Never place a clip on them.")
    if llm_backend.active():
        # Self-hosted text model: no Google key needed for this stage.
        client = None
        model_name = llm_backend.model_name()
        print(f"\U0001f916  Analyzing with local LLM at {llm_backend.base_url()} (2-pass: score → detail)...")
    else:
        print("\U0001f916  Analyzing with Gemini (2-pass: score → detail)...")
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            print("❌ Error: GEMINI_API_KEY not found in environment variables "
                  "(set it, or point LLM_BASE_URL at an OpenAI-compatible server).")
            return None
        client = genai.Client(api_key=api_key)
        model_name = os.environ.get("GEMINI_MODEL") or 'gemini-3.1-flash-lite'
        if llm_route.wants("clips"):
            print(f"\U0001f916  Text passes routed to xAI ({llm_route.model_name()}), "
                  f"{model_name} answering any call xAI does not.")
    print(f"\U0001f916  Model: {model_name} | language: {language}")
    from analysis_checkpoint import AnalysisBudgetExceeded, AnalysisCheckpoint, AnalysisUnavailable
    checkpoint = (AnalysisCheckpoint(checkpoint_dir, llm_backend.base_url() if llm_backend.active() else "gemini")
                  if checkpoint_dir else None)

    # Full word list — ground truth for snapping cut points.
    words = []
    for segment in transcript_result['segments']:
        for word in segment.get('words', []):
            words.append({'w': word['word'], 's': word['start'], 'e': word['end']})

    try:
        # Scoring windows must be able to CONTAIN a max-length clip (the detail
        # prompt keeps clips inside their candidate window), so scale them with
        # the requested band — a user asking for 60-90s clips on the default
        # 90s windows would get clips squeezed against the window walls.
        min_secs, max_secs = clip_duration_bounds()
        windows = build_transcript_windows(
            transcript_result, video_duration,
            window_seconds=max(90, int(max_secs * 1.5)))
        print(f"   Built {len(windows)} scoring window(s).")
        if avoid_segments:
            clear = sponsor_segments.windows_to_score(windows, avoid_segments)
            if clear and len(clear) < len(windows):
                print(f"   🧹 Skipping {len(windows) - len(clear)} window(s) that are mostly "
                      f"sponsor/promo/intro (SponsorBlock).")
                windows = clear
        costs = []

        # --- Pass 1: score windows in batches, keep the highest-scoring ---
        scored = []
        # Local models usually run with a 4-8k context (Ollama defaults to
        # 4096 unless OLLAMA_CONTEXT_LENGTH says otherwise) and 8 windows of
        # transcript do not fit; a silently truncated prompt scores garbage.
        SCORE_BATCH = score_batch_size()
        # The batches only split the work: the prompt scores every window it
        # is given and the shortlist below is the global top `target`. Letting
        # each batch SELECT instead (the old "up to 3 per batch") capped the
        # shortlist at 3 * n_batches, under the target for any source shorter
        # than ~30 min. See clip_selection.score_batches.
        target = shortlist_target(video_duration)
        if editorial:
            # An editorial job keeps at most candidate_review.MAX_CANDIDATES
            # moments (candidate_review.shortlist), so a long source's
            # length-based target (100 windows, ten detail calls for five
            # hours) paid for about 45 clips nobody saw. Two windows per kept
            # moment still leaves the model a choice in every detail group.
            target = min(target, 2 * candidate_review.MAX_CANDIDATES)
        heat = twitch_signals.window_heat(windows, viewer_clips) if viewer_clips else {}
        if heat:
            print(f"   👀 Viewer clips fall in {len(heat)} window(s).")

        def _payload(ws, with_signals=False):
            out = []
            for w in ws:
                item = {"id": w["id"], "start": w["start"], "end": w["end"], "text": w["text"]}
                h = heat.get(w["id"])
                if h:
                    item["viewers_clipped"] = h["clips"]
                    item["viewer_clip_views"] = h["views"]
                    item["viewer_moments"] = h["spans"][:5]
                notes = sponsor_segments.window_notes(w["start"], w["end"], avoid_segments)
                if notes:
                    item["avoid"] = notes
                if with_signals and signals:
                    from highlight_signals import related
                    cues = related(w["start"], w["end"], signals)
                    item["corroboration"] = cues
                out.append(item)
            return out

        def _score_prompt(ws):
            prompt = gemini_worker.SCORE_PROMPT_TEMPLATE.format(
                video_duration=video_duration, language=language,
                windows_json=json.dumps(_payload(ws), ensure_ascii=False))
            if editorial:
                prompt += ("\nScore complete incidents with a clear setup and payoff. Mere speech, "
                           "reaction without context, routine driving and menu navigation are weak.")
            return prompt + guidance

        try:
            llm_workers = max(1, int(os.environ.get(
                "LLM_CONCURRENCY", "2" if llm_backend.active() else "6") or 1))
        except ValueError:
            print("⚠️ LLM_CONCURRENCY is not a whole number; using the default.")
            llm_workers = 2 if llm_backend.active() else 6

        # Batches run in parallel (LLM_CONCURRENCY); each keeps its own costs
        # so the merged list stays in batch order, and each is still saved to
        # and reused from the job's checkpoint.
        batches = list(score_batches(windows, SCORE_BATCH))
        if llm_workers > 1 and len(batches) > 1:
            def _run_score_batch(batch):
                local_costs = []
                res = _run_stage_split(
                    client, model_name, batch, _score_prompt,
                    gemini_worker.ScoreResponse, "windows", local_costs, "score", checkpoint)
                return res, local_costs

            with ThreadPoolExecutor(max_workers=min(llm_workers, len(batches))) as ex:
                for res, local_costs in ex.map(_run_score_batch, batches):
                    scored.extend(res)
                    costs.extend(local_costs)
        else:
            for batch in batches:
                scored.extend(_run_stage_split(
                    client, model_name, batch, _score_prompt,
                    gemini_worker.ScoreResponse, "windows", costs, "score", checkpoint))

        # Shortlist the top windows; scale with duration so long videos surface
        # more candidates without exploding the detail call.
        scored.sort(key=lambda w: w.get("score", 0), reverse=True)
        by_id = {w["id"]: w for w in windows}
        # One slot per window: a model that scores the same id twice (it
        # happens, small local models above all) must not fill two.
        ranked_ids = list(dict.fromkeys(w.get("id") for w in scored if w.get("id") in by_id))
        shortlist = [by_id[i] for i in ranked_ids[:target]]
        if not shortlist:
            if editorial or brief:
                return None
            # Compatibility path for legacy callers. Not silent: these are
            # windows in source order, not ranked ones.
            print(f"⚠️ The scoring pass named no usable window; detailing the first "
                  f"{min(target, len(windows))} window(s) in source order instead.")
            shortlist = windows[:target]
        if heat and not brief:
            before = {w["id"] for w in shortlist}
            ranked = [by_id[w["id"]] for w in scored if w.get("id") in by_id] or windows
            shortlist = twitch_signals.promote_hot_windows(shortlist, ranked, heat, target)
            added = [w["id"] for w in shortlist if w["id"] not in before]
            if added:
                print(f"   👀 Promoted {len(added)} window(s) viewers clipped: {added}")
        marked = sponsor_segments.highlights(avoid_segments)
        if marked and not brief:
            listed = {w["id"] for w in shortlist}
            def holds_highlight(w):
                return any(w["start"] <= t < w["end"] for t in marked)
            added = [w for w in windows if w["id"] not in listed and holds_highlight(w)][:2]
            # Swapped in for the lowest-ranked windows without a highlight,
            # never added on top: a longer shortlist splits into more detail
            # groups, each asked for its own band, which doubled a pinned clip
            # count (the free plan's cap included).
            rank = {i: n for n, i in enumerate(ranked_ids)}
            room = max(0, target - len(shortlist))
            spare = [w for w in sorted(shortlist, key=lambda w: rank.get(w["id"], len(rank)),
                                       reverse=True) if not holds_highlight(w)]
            dropped = {w["id"] for w in spare[:max(0, len(added) - room)]}
            added = added[:room + len(dropped)]
            if added:
                shortlist = sorted([w for w in shortlist if w["id"] not in dropped] + added,
                                   key=lambda w: w["start"])
                print(f"   ⭐ Promoted {len(added)} window(s) with a SponsorBlock highlight: "
                      f"{[w['id'] for w in added]}")
        print(f"   Shortlisted {len(shortlist)} window(s) for detail.")

        # --- Pass 2: detailed clip extraction on the shortlist ---
        # One call for a shortlist one call can read, as always. A long
        # source's longer shortlist goes in groups, each a stretch of the
        # video asked for its own share: the count follows the length
        # (clip_selection.detail_plan).
        groups, bands, min_clips, max_clips = detail_plan(shortlist)
        if len(groups) > 1:
            print(f"   A long source: {len(groups)} detail calls, "
                  f"{min_clips}-{max_clips} clips in all.")
        if pool:
            max_clips = max(max_clips, pool)
            bands = [(lo, max(hi, min(pool, 2 * len(group)))) for group, (lo, hi) in zip(groups, bands)]
        if editorial or brief:
            min_clips = 0
            bands = [(0, hi) for _lo, hi in bands]

        def _detail_prompt_for(lo, hi):
            # A split batch keeps the full clip-count band: a short list can
            # still hold the best clips, and the model returns fewer anyway.
            def build(ws):
                prompt = gemini_worker.DETAIL_PROMPT_TEMPLATE.format(
                    video_duration=video_duration, language=language,
                    min_clips=lo, max_clips=hi,
                    min_secs=min_secs, max_secs=max_secs,
                    windows_json=json.dumps(_payload(ws, with_signals=True), ensure_ascii=False))
                if editorial:
                    prompt += ("\nReturn fewer or zero clips when the speech establishes no interesting "
                               "outcome. Treat dialogue as dialogue, including jokes and in-game claims. "
                               "Only propose an action or payoff that this interval supports. "
                               "Chat and mixed-audio spikes are leads; never treat them as evidence of "
                               "who spoke, what occurred, or whether there was a payoff.")
                return prompt + guidance
            return build

        shorts = []
        detail_jobs = list(zip(groups, bands))
        if llm_workers > 1 and len(detail_jobs) > 1:
            def _run_detail_group(item):
                group, (lo, hi) = item
                local_costs = []
                res = _run_stage_split(
                    client, model_name, group,
                    _detail_prompt_for(lo, hi),
                    gemini_worker.DetailResponse, "shorts", local_costs, "detail", checkpoint)
                return res, local_costs

            with ThreadPoolExecutor(max_workers=min(llm_workers, len(detail_jobs))) as ex:
                for res, local_costs in ex.map(_run_detail_group, detail_jobs):
                    shorts.extend(res)
                    costs.extend(local_costs)
        else:
            for group, (lo, hi) in detail_jobs:
                shorts.extend(_run_stage_split(client, model_name, group,
                                               _detail_prompt_for(lo, hi),
                                               gemini_worker.DetailResponse, "shorts", costs, "detail",
                                               checkpoint))
        if len(groups) > 1:
            shorts.sort(key=lambda s: float(s.get("start") or 0))
        if signals:
            from highlight_signals import additional_windows
            extra_windows = additional_windows(windows, shortlist, signals)
            if extra_windows:
                shorts.extend(_run_stage_split(
                    client, model_name, extra_windows, _detail_prompt_for(0, len(extra_windows)),
                    gemini_worker.DetailResponse, "shorts", costs, "detail-signals", checkpoint))
        if sponsor_segments.avoid_only(avoid_segments):
            fitted = sponsor_segments.fit_clips(shorts, avoid_segments, min_secs)
            trimmed = sum(1 for c in fitted if c.get("sponsorblock_trimmed"))
            if len(fitted) < len(shorts) or trimmed:
                print(f"   🧹 SponsorBlock: dropped {len(shorts) - len(fitted)} clip(s) on a marked "
                      f"stretch, trimmed {trimmed}.")
            shorts = fitted

        # Clamp, snap and de-overlap BEFORE counting: the floor below and the
        # trim after it must see the clips that will really ship. Deduping
        # last let two copies of one moment satisfy the floor (one clip short
        # after the dedupe) and let duplicates push distinct clips out of the
        # trim.
        settled_ids = set()

        def settle(clips):
            kept = []
            for clip in clips:
                if id(clip) in settled_ids:
                    kept.append(clip)
                    continue
                try:
                    start, end = float(clip.get("start")), float(clip.get("end"))
                except (TypeError, ValueError):
                    continue
                # The model's numbers are not validated anywhere else on this
                # path: past the end of the source, reversed or not finite,
                # the cut fails after its retries (or ships a clip much
                # shorter than its metadata says).
                if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
                    continue
                if video_duration and start >= video_duration:
                    continue
                start = max(0.0, start)
                if video_duration:
                    end = min(end, float(video_duration))
                # Keep the model's raw proposal: it is how boundary accuracy is
                # measured (distance to the nearest word before the snap; p90 was
                # 0.4-0.5 s on 8 talks, 21-sep-2026, so the snap reaches it).
                clip["proposed"] = [clip.get("start", 0), clip.get("end", 0)]
                ns, ne = snap_clip_to_words(start, end, words, video_duration,
                                            min_duration=min_secs, max_duration=max_secs)
                if video_duration:
                    ne = min(ne, float(video_duration))
                # The snap gives the model's own span back when it cannot
                # repair the length band (no word end in reach, near the end of
                # the source): the user's band still holds. Too long is cut to
                # the maximum; too short is lengthened inside the source (later
                # first, then earlier), and dropped when the source has no room.
                banded = _fit_length_band(ns, ne, video_duration, min_secs, max_secs)
                if banded is None:
                    continue
                ns, ne = banded
                if ne - ns < 1.0:
                    continue
                clip["start"], clip["end"] = ns, ne
                settled_ids.add(id(clip))
                kept.append(clip)
            deduped = dedupe_overlapping(kept)
            if len(deduped) < len(kept):
                print(f"   Dropped {len(kept) - len(deduped)} clip(s) overlapping a "
                      f"better-scored one.")
            return deduped

        shorts = settle(shorts)

        # The floor lived only in the prompt, and a prompt is not a contract:
        # the model regularly returned half of it and the job shipped that.
        # The windows it passed over are the cheap second chance — they are
        # already the best-scoring ones in the video — so they get one more
        # call for the missing clips. It may still come back empty, which is
        # the honest answer for material that does not hold more.
        if len(shorts) < min_clips:
            used = {str(s.get("source_window_id") or "") for s in shorts}
            spare = [w for w in shortlist if w["id"] not in used]
            if spare:
                missing = min_clips - len(shorts)
                print(f"   Detail returned {len(shorts)} clip(s) of {min_clips}; "
                      f"asking the {len(spare)} unused window(s) for {missing} more.")
                extra = _run_stage_split(
                    client, model_name, spare,
                    _detail_prompt_for(missing, max(missing, len(spare))),
                    gemini_worker.DetailResponse, "shorts", costs, "detail-floor", checkpoint)
                if extra and avoid_segments:
                    extra = sponsor_segments.fit_clips(extra, avoid_segments, min_secs)
                if extra:
                    before = len(shorts)
                    shorts = sorted(settle(shorts + extra),
                                    key=lambda s: float(s.get("start") or 0))
                    print(f"   Recovered {len(shorts) - before} clip(s) from them.")

        if len(shorts) > max_clips:
            # By score, never by position: the results arrive in transcript
            # order, so slicing kept the earliest clips and silently dropped
            # the back half of the video. See trim_to_best.
            dropped = len(shorts) - max_clips
            shorts = trim_to_best(shorts, max_clips)
            print(f"   Kept the {max_clips} best-scoring clip(s) of "
                  f"{max_clips + dropped}.")

        # Aggregate cost across both passes.
        cost_analysis = None
        if costs:
            cost_analysis = {
                "input_tokens": sum(c.get("input_tokens", 0) for c in costs),
                "cached_tokens": sum(c.get("cached_tokens", 0) or 0 for c in costs),
                "output_tokens": sum(c.get("output_tokens", 0) for c in costs),
                "total_cost": sum(c.get("total_cost", 0) for c in costs),
                "model": model_name,
            }
            if llm_route.wants("clips"):
                # Who answered each call, at what real cost, and why Gemini
                # answered the ones it did: the before/after of the routing.
                cost_analysis.update(llm_route.summarize(costs))
                kind = llm_route.record_job("clips", costs)
                print(f"\U0001f9fe [llm_route] clips job={kind} "
                      + json.dumps(cost_analysis.get("by_provider"), separators=(",", ":"))
                      + (f" gemini_because={json.dumps(cost_analysis['gemini_because'])}"
                         if cost_analysis.get("gemini_because") else ""))
            print(f"\U0001f4b0 Total cost ({model_name}, 2-pass, {len(costs)} calls): ${cost_analysis['total_cost']:.6f}")

        if not shorts and not editorial:
            print("⚠️ 2-pass returned no clips.")
            return None

        result = {"shorts": shorts}
        if cost_analysis:
            result["cost_analysis"] = cost_analysis
        if checkpoint:
            result["analysis_usage"] = checkpoint.report()
            print(f"   AI batches reused: {checkpoint.reused}. Requests this pass: {checkpoint.requests}.")
        return result
    except AnalysisBudgetExceeded:
        raise
    except ai_usage_refusal():
        raise  # a spending limit: reported as such, never as "no usable clips"
    except gemini_worker.GeminiBlockedError as e:
        # Content-policy rejection: propagate so the job fails with the real
        # reason instead of a generic "no clips found".
        print(f"🚫 {e}")
        raise
    except Exception as e:
        code = getattr(e, "status_code", None) or getattr(e, "code", None)
        if checkpoint and (code in (429, 502, 503, 504) or any(
                term in str(e) for term in ("503", "RESOURCE_EXHAUSTED", "429", "UNAVAILABLE"))):
            raise AnalysisUnavailable("The model is temporarily unavailable. Completed AI batches were saved.") from e
        print(f"❌ Gemini Error ({type(e).__name__}).")
        return None


# --- Speech too sparse to clip by transcript -------------------------------
# The vision path used to fire only on a missing audio TRACK. A nursery-rhyme
# video or a dashcam drive has audio, so it went through transcription, came
# back as one segment ("Uh uh"), produced one scoring window and Gemini
# returned no clips — three failed jobs on 25-aug-2026, one user twice. Speech
# is ~120-160 words/min; below these floors there is nothing to clip by words.
MIN_SPEECH_WORDS_PER_MIN = float(os.environ.get("MIN_SPEECH_WORDS_PER_MIN", "5"))
MIN_SPEECH_WORDS = int(os.environ.get("MIN_SPEECH_WORDS", "8"))


def speech_is_sparse(transcript, duration):
    """True when the transcript is too thin to drive clip selection."""
    words = sum(len((seg.get("text") or "").split())
                for seg in (transcript or {}).get("segments", []))
    minutes = max(float(duration or 0) / 60.0, 1e-6)
    return words < MIN_SPEECH_WORDS or words / minutes < MIN_SPEECH_WORDS_PER_MIN


# Silent footage is sent to Gemini as video (~300 tokens/s): an hour no longer
# fits a 1M-token window. Longer sources are analysed in near-equal stretches
# of at most VISION_SEGMENT_SECONDS, each a low-resolution proxy, and the picks
# are merged by score. VISION_MAX_SEGMENTS bounds the spend of one job.
VISION_SEGMENT_SECONDS = float(os.environ.get("VISION_SEGMENT_SECONDS", "2400"))
VISION_MAX_SEGMENTS = int(os.environ.get("VISION_MAX_SEGMENTS", "8"))


def _vision_proxy(video_path, start, end, out_path):
    """A small re-encode of [start, end] for the vision pass.

    Re-encoded, not stream-copied: a copy snaps the start to the previous
    keyframe, and every timestamp Gemini returns would then be off by up to a
    GOP. 360p at 1 fps is what Gemini samples anyway (one frame per second),
    so the proxy costs the model nothing in detail and keeps the upload far
    under the Files API size limit; the mono audio stays because a silent
    gameplay capture still has its explosions and music.

    A source whose audio cannot be decoded (a broken HLS capture: the same
    file the ASR could not read, which is why it came here) is retried
    without audio rather than failing the job.
    """
    base = ["ffmpeg", "-y", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", video_path,
            "-vf", "scale=-2:360,fps=1", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "30"]
    res = None
    # Bounded: a wedged decode must fail this stretch (its own error path),
    # not hold the job, its slot and its reservation for good. Generous: a
    # 40-minute stretch decodes in a few minutes even on a slow CPU.
    limit = 600 + 3 * max(0.0, float(end) - float(start))
    for audio in (["-c:a", "aac", "-b:a", "48k", "-ac", "1"], ["-an"]):
        try:
            res = subprocess.run(base + audio + [out_path], capture_output=True, text=True,
                                 timeout=limit)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"vision proxy {start:.0f}-{end:.0f}s timed out after {limit:.0f}s")
        if res.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            if audio == ["-an"]:
                print(f"   ℹ️ Vision proxy {start:.0f}-{end:.0f}s: audio unreadable, sent without it.")
            return
    raise RuntimeError(f"vision proxy {start:.0f}-{end:.0f}s failed: "
                       f"{(res.stderr or '').strip()[-400:]}")


def _sum_costs(costs, model_name):
    costs = [c for c in costs if c]
    if not costs:
        return None
    out = {"model": model_name,
           "price_estimated": any(c.get("price_estimated") for c in costs)}
    for key in ("input_tokens", "output_tokens", "thinking_tokens",
                "input_cost", "output_cost", "total_cost"):
        out[key] = sum(c.get(key) or 0 for c in costs)
    return out


def _viewer_hint(viewer_clips, offset, duration):
    """Prompt lines naming what viewers clipped inside [offset, offset+duration],
    in that file's own seconds, or "" when there is nothing to say."""
    inside = [c for c in viewer_clips or []
              if offset <= (c["start"] + c["end"]) / 2 < offset + duration]
    if not inside:
        return ""
    inside = sorted(inside, key=lambda c: -c.get("views", 0))[:15]
    spans = [[round(c["start"] - offset, 1), round(c["end"] - offset, 1), c.get("views", 0)]
             for c in inside]
    return ("\nVIEWER_CLIPS (moments the stream's live viewers clipped themselves, as "
            "[start, end, views] in seconds of THIS video): " + json.dumps(spans) +
            "\nTreat them as strong evidence a moment lands and cover the best of them, "
            "but still judge what you see and keep the time contract.\n")


def _watch_file(client, model_name, video_path, prompt, schema):
    """Upload one small video and ask about it. Returns ``(parsed, cost)``, or
    ``(None, None)`` when Gemini could not take the file. A busy model is asked
    again; a used-up daily quota and a policy block are raised at once."""
    file_upload = None
    try:
        file_upload = gemini_worker.upload_media(client, video_path)
        deadline = time.time() + 180
        while True:
            info = client.files.get(name=file_upload.name)
            state = str(getattr(getattr(info, "state", info), "name", "")).upper()
            if state == "ACTIVE":
                break
            if state == "FAILED":
                print("❌ Gemini could not process the video.")
                return None, None
            if time.time() > deadline:
                print("❌ Gemini video processing timed out.")
                return None, None
            time.sleep(2)
        config = genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
        )
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(
                    model=model_name, contents=[file_upload, prompt], config=config)
                gemini_worker.raise_if_blocked(response)
                return json.loads(response.text), gemini_worker._calculate_cost_analysis(response, model_name)
            except gemini_worker.GeminiBlockedError:
                raise
            except ai_usage_refusal():
                raise
            except Exception as e:
                code = getattr(e, "status_code", None) or getattr(e, "code", None)
                if attempt == 3 or not _is_transient_model_error(code, str(e)):
                    raise
                import hype_judge
                wait = hype_judge._quota(e)  # raises when today's quota is gone
                wait = wait + 1 if wait is not None else 5 * attempt
                print(f"⚠️ Gemini is busy (attempt {attempt}/3), asking again in {wait:.0f}s.")
                time.sleep(wait)
    finally:
        if file_upload is not None:
            try:
                client.files.delete(name=file_upload.name)
            except Exception:
                pass


def _fit_length_band(start, end, total, min_secs, max_secs):
    """``(start, end)`` held to the user's clip length band, or None. A span
    over the maximum is cut to it; one under the minimum is lengthened inside
    ``[0, total]`` (later first, then earlier). None when the source has no
    room for the minimum (a source shorter than it gives its whole length)."""
    start, end = float(start), float(end)
    if end - start > max_secs + 0.5:
        end = start + max_secs
    if end - start < min_secs - 0.5:
        if total:
            total = float(total)
            end2 = min(total, start + min_secs)
            start2 = max(0.0, min(start, end2 - min_secs))
            if end2 - start2 >= min_secs - 0.5 or (start2 <= 0.0 and end2 >= total):
                print(f"   Clip {start:.1f}-{end:.1f}s was under the {min_secs:.0f}s minimum; "
                      f"lengthened to {start2:.1f}-{end2:.1f}s.")
                start, end = start2, end2
        if end - start < min_secs - 0.5 and not (total and start <= 0.0 and end >= float(total)):
            print(f"   Dropped a {end - start:.1f}s clip: under the {min_secs:.0f}s minimum "
                  "and no room in the source to lengthen it.")
            return None
    return round(start, 3), round(end, 3)


def _visual_pass(client, model_name, video_path, duration, language,
                 min_clips, max_clips, min_secs, max_secs, hint=""):
    """One vision call over one file. Returns ``(shorts, cost)``; ``shorts``
    are clamped to ``[0, duration]`` of THAT file. Returns ``(None, None)``
    when Gemini could not take the file; raises GeminiBlockedError."""
    prompt = gemini_worker.VISUAL_PROMPT_TEMPLATE.format(
        video_duration=duration, language=language,
        min_clips=min_clips, max_clips=max_clips,
        min_secs=min_secs, max_secs=max_secs) + (hint or "")
    parsed, cost = _watch_file(client, model_name, video_path, prompt, gemini_worker.VisualResponse)
    if parsed is None:
        return None, None
    clean = []
    shorts = parsed.get("shorts") if isinstance(parsed, dict) else None
    for s in shorts if isinstance(shorts, list) else []:
        if not isinstance(s, dict):
            continue
        # The model's numbers, checked like the transcript path's: not finite,
        # reversed or past the end is dropped (NaN once became the whole
        # stretch), and the clip is held to the user's length band.
        try:
            start, end = float(s.get("start")), float(s.get("end"))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start or start >= float(duration):
            continue
        banded = _fit_length_band(max(0.0, start), min(float(duration), end), duration, min_secs, max_secs)
        if banded is None or banded[1] - banded[0] < 1.0:
            continue
        s["start"], s["end"] = banded
        clean.append(s)
    return clean, cost


def _mark_render_failed(clip):
    """A clip whose render failed, recorded so: ``quality.valid`` False is
    what makes the API leave it out of the result (``_clips_actually_rendered``)
    whatever a failed attempt left on disk under its name."""
    quality = clip.get("quality") if isinstance(clip.get("quality"), dict) else {}
    issues = [str(x) for x in quality.get("issues") or [] if isinstance(x, str)] \
        if isinstance(quality.get("issues"), list) else []
    if quality.get("valid") is not False:
        issues.append("The clip could not be rendered.")
    clip["quality"] = {**quality, "valid": False, "issues": issues}
    return clip


def auto_replace_failed(shorts, failed, pool, check, render):
    """Replace each clip of ``failed`` (indexes into ``shorts``) that could not
    be rendered with the next moment of ``pool`` (the job's reserve) that
    holds up, rendered with ``render(i, clip)``. A replacement that fails too
    leaves the original record in place, still failed, so the job reports the
    clip as missing instead of naming a moment whose file is not on disk (or
    is the failed original's). Returns the indexes replaced."""
    import regenerate

    replaced = []
    for i in failed:
        candidate, _refused = regenerate.next_candidate(pool, check, candidate_review.holds)
        if candidate is None:
            print(f"   ℹ️ No other moment held up to replace clip {i+1}.")
            break
        original = shorts[i]
        candidate["replaced"] = regenerate.replaced(original, "render_failed")
        print(f"   🔁 Clip {i+1} could not be rendered: replacing it with the next moment.")
        shorts[i] = candidate
        try:
            ok = render(i, shorts[i])
            if not ok:
                print(f"   ❌ The replacement for clip {i+1} failed too.")
        except Exception as e:
            ok = False
            print(f"   ❌ The replacement for clip {i+1} failed too: {type(e).__name__}: {e}")
        if ok:
            replaced.append(i)
        else:
            shorts[i] = _mark_render_failed(original)
            print(f"   Clip {i+1} is reported as not rendered.")
    return replaced


def _replacement(index, output_dir, input_video):
    """(clips_data, video_title, source duration) of the finished job in
    ``output_dir`` with clip ``index`` swapped for the next moment of its
    reserve that holds up (regenerate.py). When none does, the clips are left
    as they were and ``clips_data["replacement"]`` says why."""
    import glob as _glob
    import candidate_review
    import regenerate

    found = sorted(_glob.glob(os.path.join(output_dir, "*_metadata.json")))
    if len(found) != 1:
        raise RuntimeError("The job's clips could not be found.")
    with open(found[0]) as f:
        data = json.load(f)
    title = os.path.basename(found[0])[:-len("_metadata.json")]
    shorts = data.get("shorts") if isinstance(data.get("shorts"), list) else []
    if not 0 <= index < len(shorts):
        raise RuntimeError("That clip is not in this job.")
    if data.get("source_video") != os.path.basename(input_video):
        raise RuntimeError("This is not the source the job was made from.")
    cap = cv2.VideoCapture(input_video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / fps if fps > 0 else 0
    cap.release()
    if duration <= 0:
        raise RuntimeError("Could not determine the source video duration.")
    transcript = data.get("transcript") if isinstance(data.get("transcript"), dict) else {}
    key = os.environ.get("GEMINI_API_KEY")
    pool = list(data.get("reserve") or []) if isinstance(data.get("reserve"), list) else []

    def check(entry):
        entry = regenerate.clean(entry, duration)
        if entry is None:
            return None
        print(f"   Checking the next moment ({entry['start']:.1f}s-{entry['end']:.1f}s)…", flush=True)
        return candidate_review.assess_clip(input_video, entry, transcript, key, gameplay=True)

    clip, refused = regenerate.next_candidate(pool, check, candidate_review.holds)
    data["reserve"] = pool
    number = index + 1
    if clip is None:
        data["replacement"] = {
            "clip": number, "status": "none", "checked": refused,
            "message": (f"Clip {number} was kept: " + (f"{refused} other moment{'s' if refused != 1 else ''} "
                        "did not hold up when checked" if refused else "this video has no other moment left")
                        + ". Nothing weaker was used instead.")}
        return data, title, duration, None
    previous = shorts[index]
    clip["replaced"] = regenerate.replaced(previous, "requested")
    shorts[index] = clip
    verified = bool((clip.get("assessment") or {}).get("checked"))
    data["replacement"] = {"clip": number, "status": "replaced", "checked": refused + 1,
                           "message": (f"Clip {number} was replaced with the next moment that held up." if verified else
                                       f"Clip {number} was replaced with the next moment. It could not be checked "
                                       "by a model: watch it before posting.")}
    print(f"🔁 Clip {number}: {clip.get('video_title_for_youtube_short') or 'next moment'}", flush=True)
    return data, title, duration, previous


def _gameplay_clips(client, model_name, video_path, duration, *, transcript, language, limit,
                    viewer_clips, guidance, cache_dir):
    """The vision pass for a game (gaming_moments.py): watch every stretch
    with its sound, then fit the best moments between the source's cuts.
    None when no stretch could be watched, so the caller can read instead."""
    import gaming_moments
    import highlight_signals as loudness

    min_secs, max_secs = clip_duration_bounds()
    try:
        peaks = loudness.audio_peaks(video_path, duration)
    except (OSError, ValueError):
        peaks = []
    parts = gaming_moments.stretches(duration)
    per_stretch = max(4, min(10, math.ceil(2 * limit / len(parts)) + 2))
    print(f"🎮  Watching the gameplay with {model_name}: {len(parts)} stretch(es), "
          f"{len(peaks)} loud moment(s) as leads.")
    found, costs, watched = [], [], 0
    limit_hit = None
    tmp_dir = os.path.join(os.path.dirname(os.path.abspath(video_path)), f".vision_{uuid.uuid4().hex[:8]}")
    os.makedirs(tmp_dir, exist_ok=True)

    def cut(i):
        path = os.path.join(tmp_dir, f"part{i}.mp4")
        _vision_proxy(video_path, *parts[i], path)
        return path

    # On a CPU the small copy of a stretch takes as long as the model's answer:
    # the next one is made while this one is being watched.
    ahead = ThreadPoolExecutor(max_workers=1)
    copies = {}
    try:
        jobs = []
        for i, (s0, s1) in enumerate(parts):
            length = round(s1 - s0, 3)
            prompt = (gemini_worker.GAMEPLAY_PROMPT_TEMPLATE.format(
                          max_clips=per_stretch, clock=gaming_moments.clock(length), language=language,
                          min_secs=min_secs, max_secs=max_secs)
                      + (guidance or "") + _viewer_hint(viewer_clips, s0, length)
                      + gaming_moments.leads(transcript, peaks, s0, s1))
            saved, moments, shared = None, None, None
            if cache_dir:
                # The source's size and modification time: a source cut or
                # replaced in place (same size, other bytes) is watched again.
                key = hashlib.sha256(json.dumps([model_name, prompt, s0, s1, _file_stamp(video_path)]).encode()).hexdigest()
                saved = os.path.join(cache_dir, f"gameplay-{key[:24]}.json")
                try:
                    with open(saved) as f:
                        kept = json.load(f)
                    # Read as data: a list of objects, each checked again by
                    # gaming_moments.proposals like a fresh answer.
                    if not (isinstance(kept, dict) and isinstance(kept.get("moments"), list)):
                        raise ValueError("no list of moments")
                    moments = [m for m in kept["moments"] if isinstance(m, dict)]
                except FileNotFoundError:
                    pass
                except (OSError, ValueError) as e:
                    print(f"⚠️ Saved answer for stretch {i + 1} unreadable ({type(e).__name__}: {e}); "
                          "watching it again.")
                    moments = None
            # Another job on the same footage (same bytes, model, prompt and
            # stretch) watched this already: ai_cache, not a new charge.
            source_digest = ai_cache.digest(video_path) if ai_cache.enabled() else None
            if source_digest:
                shared = ai_cache.key("gameplay-watch", model_name, prompt, s0, s1, source_digest,
                                      _schema_identity(gemini_worker.GameplayMoments))
                if moments is None:
                    kept = ai_cache.get("gameplay-watch", shared)
                    with contextlib.suppress(Exception):
                        moments = list(gemini_worker.GameplayMoments.model_validate(kept).model_dump()["moments"])
            jobs.append((i, s0, length, prompt, saved, moments, shared))
        to_watch = [job[0] for job in jobs if job[5] is None]
        for i, s0, length, prompt, saved, moments, shared in jobs:
            cost, label = None, f"{i + 1}/{len(parts)}"
            if moments is not None:
                print(f"   stretch {label}: answer already paid for (this job's earlier run or the AI cache)")
            else:
                for j in to_watch[to_watch.index(i):][:2]:
                    if j not in copies:
                        copies[j] = ahead.submit(cut, j)
                proxy = None
                try:
                    proxy = copies[i].result()
                    answer, cost = _watch_file(client, model_name, proxy, prompt, gemini_worker.GameplayMoments)
                except gemini_worker.GeminiBlockedError as e:
                    # One stretch the policy refuses must not hide the others.
                    print(f"⚠️ Stretch {label} was refused: {e}")
                    continue
                except ai_usage_refusal() as e:
                    # Every later stretch would be refused too: none is cut or
                    # uploaded, and with nothing watched the job says why.
                    limit_hit = e
                    print(f"❌ {e} The remaining stretches were not watched.")
                    break
                except Exception as e:
                    print(f"⚠️ Stretch {label} could not be watched ({type(e).__name__}).")
                    continue
                finally:
                    if proxy and os.path.exists(proxy):
                        os.remove(proxy)
                if answer is None:
                    continue
                moments = answer.get("moments") if isinstance(answer, dict) else None
                if not isinstance(moments, list):
                    print(f"⚠️ Stretch {label}: the answer held no list of moments.")
                    moments = []
                if saved:
                    os.makedirs(cache_dir, exist_ok=True)
                    write_json_atomic(saved, {"moments": moments})
                if shared:
                    ai_cache.put("gameplay-watch", shared, {"moments": moments}, cost_usd=ai_cache.cost_of(cost),
                                 model=model_name)
            watched += 1
            costs.append(cost)
            clips = gaming_moments.proposals(moments, s0, length, peaks)
            found.extend(clips)
            print(f"   stretch {label} ({gaming_moments.clock(s0)}-{gaming_moments.clock(s0 + length)}): "
                  f"{len(clips)} moment(s)", flush=True)
    finally:
        ahead.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if not watched:
        if limit_hit is not None:
            raise limit_hit
        return None
    words = sorted(({"s": float(w["start"]), "e": float(w["end"])}
                    for segment in (transcript or {}).get("segments") or [] for w in segment.get("words") or []),
                   key=lambda w: w["s"])
    import moment_bounds
    dropped = {}
    print(f"   {len(found)} moment(s) found. Fitting the best ones between the source's cuts…", flush=True)
    shorts = gaming_moments.choose(
        found, limit=limit, words=words, duration=duration, min_seconds=min_secs, max_seconds=max_secs,
        cuts=lambda a, b: moment_bounds.hard_cuts(video_path, a, min(b, duration)), dropped=dropped)
    cost = _sum_costs(costs, model_name)
    if cost:
        print(f"💰 Vision cost ({model_name}): ${cost.get('total_cost', 0):.6f}")
    return {"shorts": shorts, "considered": len(found), "dropped": dropped, "watched_stretches": [watched, len(parts)],
            **({"cost_analysis": cost} if cost else {})}


def get_visual_clips(video_path, video_duration, language="en", viewer_clips=None, editorial=False,
                     transcript=None, pool=None, cache_dir=None):
    """Clip a SILENT video by vision: Gemini watches the footage and picks the
    most engaging visual moments (no transcript). Returns the same
    {"shorts", "cost_analysis"} shape as get_viral_clips, or None.

    Gemini always watches a 360p/1 fps proxy (``_vision_proxy``), never the
    source file: a broken capture (unreadable audio, MPEG-TS in MP4) made the
    model answer 400 INVALID_ARGUMENT, and a raw upload runs to hundreds of
    MB. A source longer than VISION_SEGMENT_SECONDS is watched stretch by
    stretch (``vision_segments``), and the picks are merged, de-overlapped
    and cut to the best ``CLIP_TARGET_MAX`` by score: a silent multi-hour
    console capture used to fail at the model."""
    print("🎥  Finding moments in the picture with Gemini vision...")
    brief = os.environ.get("CLIP_MOMENT_BRIEF", "")
    guidance = moment_search.prompt_hint(brief) + content_types.prompt_hint(os.environ.get(content_types.OPTION))
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        if llm_backend.active():
            print("❌ This video has no usable speech, so it has to be clipped by "
                  "watching it, and that needs Gemini (a text-only LLM server "
                  "cannot see the footage). Add a GEMINI_API_KEY for silent videos.")
        else:
            print("❌ Error: GEMINI_API_KEY not found.")
        return None
    client = genai.Client(api_key=api_key)
    model_name = os.environ.get("GEMINI_MODEL") or 'gemini-3.1-flash-lite'

    if content_types.is_gaming(os.environ.get(content_types.OPTION)):
        return _gameplay_clips(
            client, model_name, video_path, float(video_duration), transcript=transcript, language=language,
            limit=pool or candidate_review.MAX_CANDIDATES, viewer_clips=viewer_clips, guidance=guidance,
            cache_dir=cache_dir)

    # The vision path has no scoring windows to derive a count from, so the
    # env targets (user request) apply directly over the classic 3-15.
    def _env_int(name, default):
        try:
            return max(1, int(os.environ.get(name, "")))
        except ValueError:
            return default
    v_min_clips = _env_int("CLIP_TARGET_MIN", 3)
    v_max_clips = max(v_min_clips, _env_int("CLIP_TARGET_MAX", 15))
    v_min_secs, v_max_secs = clip_duration_bounds()

    segments = vision_segments(video_duration, VISION_SEGMENT_SECONDS, VISION_MAX_SEGMENTS)
    try:
        # Seconds the model actually watches: past VISION_MAX_SEGMENTS the
        # stretches are spread over the whole source with gaps between them,
        # so the last stretch's end is no longer the footage covered.
        covered = sum(end - start for start, end in segments)
        if len(segments) == 1:
            print(f"🎥  Model: {model_name} | watching a 360p/1 fps proxy of "
                  f"{os.path.basename(video_path)}")
        else:
            print(f"🎥  Model: {model_name} | {len(segments)} stretches of "
                  f"~{(segments[0][1] - segments[0][0]) / 60:.0f} min"
                  + (f" ({covered / 60:.0f} of {video_duration / 60:.0f} min, "
                     f"spread across the source; VISION_MAX_SEGMENTS)"
                     if covered < float(video_duration) - 1 else ""))
        # A long silent source gives clips in proportion to its length too
        # (clip_selection.vision_targets); a short one keeps the classic band.
        per_min, per_max, v_min_clips, v_max_clips = vision_targets(
            covered, len(segments), v_min_clips, v_max_clips)
        if editorial or brief:
            per_min = 0
        clean, costs = [], []
        answered = False
        limit_hit = None
        tmp_dir = os.path.join(os.path.dirname(os.path.abspath(video_path)),
                               f".vision_{uuid.uuid4().hex[:8]}")
        os.makedirs(tmp_dir, exist_ok=True)
        try:
            for i, (s0, s1) in enumerate(segments):
                proxy = os.path.join(tmp_dir, f"part{i}.mp4")
                try:
                    _vision_proxy(video_path, s0, s1, proxy)
                    hint = _viewer_hint(viewer_clips, s0, s1 - s0)
                    shorts, cost = _visual_pass(
                        client, model_name, proxy, round(s1 - s0, 3), language,
                        per_min, per_max, v_min_secs, v_max_secs,
                        hint=(hint or "") + guidance if guidance else hint)
                    answered = answered or shorts is not None
                except gemini_worker.GeminiBlockedError:
                    raise
                except ai_usage_refusal() as e:
                    # A spending limit refuses every later stretch too: stop
                    # cutting and uploading them.
                    limit_hit = e
                    left = len(segments) - i
                    print(f"❌ {e} {left} stretch{'es' if left != 1 else ''} of the video "
                          f"{'were' if left != 1 else 'was'} not watched.")
                    break
                except Exception as e:
                    # One bad stretch must not sink the other hours.
                    print(f"⚠️ Vision stretch {i + 1}/{len(segments)} failed: {e}")
                    continue
                finally:
                    if os.path.exists(proxy):
                        os.remove(proxy)
                costs.append(cost)
                for sh in shorts or []:
                    sh["start"] = round(sh["start"] + s0, 3)
                    sh["end"] = round(min(float(video_duration), sh["end"] + s0), 3)
                    clean.append(sh)
                print(f"   stretch {i + 1}/{len(segments)}: {len(shorts or [])} pick(s)")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        clean.sort(key=lambda c: c["start"])
        clean = trim_to_best(dedupe_overlapping(clean), v_max_clips)

        if not clean:
            if limit_hit is not None:
                raise limit_hit
            print("⚠️ Vision pass returned no usable clips.")
            return {"shorts": []} if editorial and answered else None
        cost = _sum_costs(costs, model_name)
        if cost:
            print(f"💰 Vision cost ({model_name}): ${cost.get('total_cost', 0):.6f}")
        result = {"shorts": clean}
        if cost:
            result["cost_analysis"] = cost
        return result
    except gemini_worker.GeminiBlockedError as e:
        print(f"🚫 {e}")
        raise
    except ai_usage_refusal():
        raise  # a spending limit: reported as such by the caller
    except Exception as e:
        print(f"❌ Gemini vision error: {e}")
        return None

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="AutoCrop-Vertical with Viral Clip Detection.")
    
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('-i', '--input', type=str, help="Path to the input video file.")
    input_group.add_argument('-u', '--url', type=str, help="YouTube URL to download and process.")
    
    parser.add_argument('-o', '--output', type=str, help="Output directory or file (if processing whole video).")
    parser.add_argument('--keep-original', action='store_true', help="Keep the downloaded YouTube video.")
    parser.add_argument('--skip-analysis', action='store_true', help="Skip AI analysis and convert the whole video.")
    parser.add_argument('--format', type=str, default="auto", choices=["auto", "vertical", "horizontal", "square"],
                        help="Output aspect: vertical/auto (9:16), horizontal (keep 16:9), square (1:1).")
    parser.add_argument('--framing-method', choices=framing.FRAMING_METHODS,
                        help="Framing method for vertical or square output.")
    parser.add_argument('--transcript', type=str,
                        help="Path to a precomputed transcript JSON (transcribe_media shape); skips transcription.")
    parser.add_argument('--source-audio-language', help="Use an available YouTube audio language code.")
    parser.add_argument("--highlight-discovery", action="store_true",
                        help="Use the highlight review pipeline and available replay evidence.")
    parser.add_argument("--chat-offset", type=float, default=0.0,
                        help="Seconds added to the imported chat timestamps.")
    parser.add_argument("--audio-first", action="store_true",
                        help="Defer full video retrieval for a compatible YouTube recording.")
    parser.add_argument('--prepare-only', action='store_true',
                        help="Fetch the source (download, cut to the paid minutes), print "
                             "SOURCE_READY <path> and exit: a remote worker renders it.")
    review_args = parser.add_mutually_exclusive_group()
    review_args.add_argument('--review-candidates', action='store_true',
                             help="Save a candidate review and stop before rendering.")
    review_args.add_argument('--render-candidates', nargs='+', type=int, metavar="ID",
                             help="Render only these IDs from the saved review in the output directory.")
    review_args.add_argument('--replace-clip', type=int, metavar="N",
                             help="Replace clip N of the finished job in the output directory with the next "
                                  "moment it kept in reserve (regenerate.py).")
    review_args.add_argument('--index-review-transcript', action='store_true',
                             help="Transcribe gaps in a saved audio-first review, using its retained audio.")

    parser.add_argument('--fetch-windows', action='store_true',
                        help='Fetch full-quality windows requested by a remote worker, then exit.')

    args = parser.parse_args()
    # Every Gemini call of this job is counted and held to its limits
    # (ai_usage.py); the API passes the job id and the shared ledger.
    import ai_usage
    ai_usage.install()
    if args.fetch_windows:
        sys.exit(fetch_windows_for_worker(args.url, args.output))
    if args.index_review_transcript:
        saved = candidate_review.read(args.output) if args.output else None
        if not saved or not saved.get("deferred"):
            parser.error("Full transcription needs a saved audio-first review.")
        print("Transcribing remaining source audio for search.", flush=True)
        _complete_review_transcript(saved, args.output, [(0, saved["source_duration"])])
        print("Full source transcript is ready.", flush=True)
        sys.exit(0)
    if args.review_candidates or args.render_candidates:
        if args.skip_analysis or args.prepare_only or not args.output:
            parser.error("Candidate review needs an output directory and a clip-generation run.")
    if args.replace_clip is not None and (args.replace_clip < 1 or not args.input or not args.output
                                          or args.skip_analysis or args.prepare_only):
        parser.error("Replacing a clip needs its job's source (-i), its output directory and a clip number.")
    if (args.audio_first or args.highlight_discovery) and not args.review_candidates:
        parser.error("Highlight discovery requires candidate review.")
    if args.audio_first and not args.url:
        parser.error("Audio-first review needs a YouTube recording URL.")
    import livestream
    from analysis_checkpoint import AnalysisBudgetExceeded, AnalysisUnavailable
    from youtube_io import normalize_audio_language
    selected_audio = normalize_audio_language(args.source_audio_language)
    if args.source_audio_language is not None:
        if not selected_audio:
            parser.error("Source audio language must be a language code such as en or pt-BR.")
        if not livestream.youtube_url(args.url):
            parser.error("Source audio language requires a YouTube video URL.")
    if not math.isfinite(args.chat_offset):
        parser.error("Chat offset must be finite.")
    if args.chat_offset:
        os.environ["HIGHLIGHT_CHAT_OFFSET"] = str(args.chat_offset)
    staged_source = None
    highlight_signals = None
    output_format = args.format
    export_preset = os.environ.get("CLIP_EXPORT_RESOLUTION")
    if export_preset and export_preset not in export_quality.RESOLUTION_PRESETS:
        parser.error("Choose an available export resolution.")
    source_short_edge = export_quality.HIGH_RESOLUTION_PRESETS.get(export_preset)
    framing_method = framing.resolve(args.framing_method)
    exact_range = os.environ.get("CLIP_EXACT_RANGE") == "1"
    moment_brief = os.environ.get("CLIP_MOMENT_BRIEF", "")
    visual_scan = not exact_range and os.environ.get("CLIP_VISUAL_DISCOVERY") == "1"
    if visual_scan and args.audio_first:
        parser.error("On-screen discovery needs full-source review.")
    use_hype = args.highlight_discovery and livestream.hype_enabled() and not (moment_brief or visual_scan)
    import endcard
    import media_library
    generation_endcard = endcard.generation_config(os.environ.get("CLIP_ENDCARD_JSON"), allow_asset=True)
    import campaigns
    generation_campaign = campaigns.parse(os.environ.get(campaigns.OPTION))
    if generation_campaign:
        generation_endcard = campaigns.layer(generation_campaign)
    generation_intro = os.environ.get("CLIP_INTRO_ID") or None
    import video_looks
    generation_look = os.environ.get("CLIP_COLOR_LOOK", "original")
    if generation_look not in video_looks.LOOKS:
        parser.error("Choose an available visual look.")
    from creation_presets import caption_style
    try:
        generation_captions = caption_style(os.environ.get("CLIP_CAPTION_PRESET"),
                                           os.environ.get("CLIP_CAPTION_ACCENT"))
        intro_seconds = media_library.intro_duration(generation_intro)
    except (ValueError, media_library.MediaLibraryError) as exc:
        parser.error(str(exc))
    # A game is watched, not read (gaming_moments.py): the crash is on the
    # screen and nobody narrates it. Without Gemini the transcript still works.
    import candidate_review
    import content_types  # noqa: F811 - this block also runs on its own (tests exec it)
    import viral_edit
    gaming = not exact_range and content_types.is_gaming(os.environ.get(content_types.OPTION))
    if gaming and not args.audio_first and os.environ.get("GEMINI_API_KEY"):
        visual_scan = True
    if gaming:
        # Half the frame is game instead of 40%, with its facecam kept whole.
        os.environ.setdefault("GAMEPLAY_ZOOM", "1.6")
    editorial = not exact_range and (args.review_candidates or gaming or framing.gameplay_like(framing_method))
    # An automatic job picks its clips here: more are proposed than asked for,
    # and the checks choose among them.
    wanted_clips = None
    if os.environ.get("CLIP_TARGET_MAX", "").isdigit():
        wanted_clips = int(os.environ["CLIP_TARGET_MAX"]) or None
    automatic = editorial and not args.review_candidates
    moment_pool = (min(40, wanted_clips + max(3, wanted_clips // 2)) if wanted_clips
                   else candidate_review.MAX_CANDIDATES if gaming else None) if automatic else None

    script_start_time = time.time()

    # Every encode of this job (bin/ffmpeg, gpu_render) that waits for an
    # NVENC slot appends its seconds here; JOB_CPU reports the sum.
    try:
        import tempfile
        _fd, _nvenc_wait_log = tempfile.mkstemp(prefix="nvenc-wait-")
        os.close(_fd)
        os.environ["NVENC_WAIT_LOG"] = _nvenc_wait_log
    except OSError:
        _nvenc_wait_log = None

    def _nvenc_waits():
        """(seconds waited in total, encodes that waited) from the wait log."""
        if not _nvenc_wait_log:
            return 0, 0
        total = n = 0
        try:
            with open(_nvenc_wait_log) as f:
                for line in f:
                    try:
                        total += int(line.strip())
                        n += 1
                    except ValueError:
                        pass
            os.remove(_nvenc_wait_log)
        except OSError:
            pass
        return total, n

    def _report_job_cpu():
        """CPU time of the whole job (this process + every ffmpeg it waited
        for) for app.py's log, to compare pipeline versions per job."""
        import resource
        own = resource.getrusage(resource.RUSAGE_SELF)
        kids = resource.getrusage(resource.RUSAGE_CHILDREN)
        py_s = own.ru_utime + own.ru_stime
        children_s = kids.ru_utime + kids.ru_stime
        # Where Parakeet ran (None: this job did not load it). A "cpu" here on
        # a GPU host means the image shipped onnxruntime without CUDA.
        asr = sys.modules.get("transcribe_backends")
        nvenc_wait_s, nvenc_waits = _nvenc_waits()
        print("JOB_CPU " + json.dumps({
            "wall_s": round(time.time() - script_start_time, 1),
            "process_peak_rss_mib": round(own.ru_maxrss / 1024, 1),
            "largest_child_peak_rss_mib": round(kids.ru_maxrss / 1024, 1),
            "cpu_s": round(py_s + children_s, 1), "py_s": round(py_s, 1),
            "children_s": round(children_s, 1), "gpu_decode": dict(gpu_decode.STATS),
            "asr_device": getattr(asr, "PARAKEET_DEVICE", None),
            # Time spent waiting for the host-wide slots (ASR_HOST_SLOTS,
            # JOB_NVENC_SLOTS), to size them from data.
            "asr_wait_s": round(float((getattr(asr, "ASR_WAIT", None) or {}).get("s", 0.0)), 1),
            "nvenc_wait_s": nvenc_wait_s, "nvenc_waits": nvenc_waits,
        }), flush=True)

    import atexit
    atexit.register(_report_job_cpu)

    def _ensure_dir(path: str) -> str:
        """Create directory if missing and return the same path."""
        if path:
            os.makedirs(path, exist_ok=True)
        return path

    def _is_output_dir(path: str) -> bool:
        # Missing extensionless paths are directories; existing files (even
        # without an extension) and explicit filenames keep their meaning.
        return (os.path.isdir(path) or path.endswith(("/", os.sep))
                or (not os.path.exists(path) and not os.path.splitext(path)[1]))
    
    # A light-source job (light_source.py): what the download handed back, and
    # the windows fetched once the clips are known.
    light_state, download_route, source_evidence = {}, {}, {}
    light_mode = False
    light_remote = False
    light_windows = None

    # What the stream's viewers clipped (Twitch VODs only; [] otherwise or
    # without TWITCH_CLIENT_ID). A URL call, so it runs before the download and
    # the early pick below gets it too.
    viewer_clips = []
    # What SponsorBlock's viewers marked on a YouTube video (sponsor reads,
    # subscribe reminders, intros..): the picker keeps clips off them.
    # URL-only too, for the same reason. [] for anything else or SPONSORBLOCK=0.
    sponsor_marks = []
    if args.url and not (args.skip_analysis or args.prepare_only or args.render_candidates or exact_range):
        viewer_clips = twitch_signals.viewer_clips_for_job(args.url, 0)
        sponsor_marks = sponsor_segments.segments_for_job(args.url)

    # 1. Get Input Video
    if args.url:
        # For multi-clip runs, treat --output as an OUTPUT DIRECTORY (create it if needed).
        # For whole-video runs (--skip-analysis), --output can be a file path.
        if args.output and not args.skip_analysis:
            output_dir = _ensure_dir(args.output)
        else:
            # If output is a directory, use it; if it's a filename, use its directory; else default "."
            if args.output and _is_output_dir(args.output):
                output_dir = _ensure_dir(args.output)
            elif args.output:
                output_dir = os.path.dirname(args.output) or "."
            else:
                output_dir = "."
        
        if args.audio_first:
            import source_cache
            if (source_short_edge or not source_cache.enabled()
                    or not source_cache.fetch(args.url, output_dir, audio_language=selected_audio)):
                focused_transcript = partial(transcribe_ranges_job, checkpoint_dir=output_dir)
                try:
                    data = livestream.discover(
                        args.url, output_dir, transcribe=transcribe_video, analyze=get_viral_clips,
                        load_transcript=load_transcript_checkpoint, save_transcript=save_transcript_checkpoint,
                        require_speech=lambda words, dur: not speech_is_sparse(words, dur),
                        output_format=output_format, framing_method=framing_method,
                        transcribe_ranges=focused_transcript, viewer_clips=viewer_clips,
                        audio_language=selected_audio, moment_brief=moment_brief, source_short_edge=source_short_edge,
                        stream_transcript=focused_transcript)
                except livestream.DiscoveryDownloadInterrupted as exc:
                    sys.exit(f"DISCOVERY_DOWNLOAD_RESUMABLE {exc}")
                except (livestream.DiscoveryUnavailable, livestream.range_media.RangeUnavailable) as exc:
                    sys.exit(f"❌ {exc}")
                except (AnalysisUnavailable, AnalysisBudgetExceeded) as exc:
                    sys.exit(f"ANALYSIS_RESUMABLE {exc}")
                except ai_usage_refusal() as exc:
                    sys.exit(f"❌ {exc}")
                print(f"Candidate review ready. {len(data['shorts'])} moment(s) to review.")
                sys.exit(0)
            print("A full-quality source is cached. Reusing it for highlight review.")
        if args.render_candidates:
            plan = candidate_review.read(output_dir)
            if not plan or not plan.get("deferred"):
                parser.error("A saved audio-first review is required to render from a URL.")
            try:
                staged_source = livestream.inspect_source(args.url, plan["deferred"], source_short_edge=source_short_edge)
            except livestream.DiscoveryUnavailable as exc:
                sys.exit(str(exc))
            input_video = None
            video_title = sanitize_filename(staged_source.summary["title"] or staged_source.summary["id"])

        # Transcription (and the Gemini pick) start on the audio track while the
        # video is still downloading; see download_youtube_video(on_audio=).
        # Not for a MAX_SOURCE_MINUTES job (the video is always cut, so the
        # early words would cover too much), nor when a checkpoint or a
        # precomputed transcript already has them. SOURCE_CAP_MINUTES is set on
        # every metered job but only cuts a download clearly longer than the
        # reservation; when it does, the early result is dropped below.
        early = {"lock": threading.Lock(), "done": threading.Event(), "started": False,
                 "abandoned": False, "invalid": False, "transcript": None, "clips": None}

        def _early_work(audio_path, audio_duration):
            try:
                t = transcribe_video(audio_path)
                early["transcript"] = t
                if audio_duration and not speech_is_sparse(t, audio_duration):
                    early["analysis_duration"] = float(audio_duration)
                    if not args.review_candidates and not visual_scan:
                        early["clips"] = get_viral_clips(
                            t, early["analysis_duration"], viewer_clips=viewer_clips,
                            editorial=editorial, checkpoint_dir=output_dir,
                            avoid_segments=sponsor_marks, pool=moment_pool)
            except Exception as e:
                print(f"   ℹ️ Early transcription skipped ({type(e).__name__}: {e}).")
                early["transcript"] = early["clips"] = None
            finally:
                early["done"].set()
                try:
                    os.remove(audio_path)
                except OSError:
                    pass

        def _on_audio(audio_path, audio_duration):
            with early["lock"]:
                if early["abandoned"]:
                    return
                early["started"] = True
            threading.Thread(target=_early_work, args=(audio_path, audio_duration),
                             daemon=True).start()

        # These workflows need their retained full-quality source for review,
        # precise ranges or a selected audio track. Ordinary clip jobs can use
        # the light copy plus full-quality render windows.
        light_wanted = (os.environ.get("LIGHT_SOURCE", "").strip() == "1"
                        and staged_source is None and not selected_audio and not visual_scan and not source_short_edge
                        and not (args.skip_analysis or args.review_candidates or args.render_candidates
                                 or args.audio_first or args.highlight_discovery or exact_range or editorial)
                        and is_youtube_url(args.url))
        use_early = (not (args.skip_analysis or args.transcript or exact_range)
                     and not args.prepare_only and not light_wanted
                     # The hype engine transcribes only its candidate windows.
                     and not use_hype
                     and os.environ.get("EARLY_AUDIO", "1").strip() != "0"
                     and not os.environ.get("MAX_SOURCE_MINUTES", "").strip()
                     and not os.path.exists(os.path.join(output_dir, TRANSCRIPT_CHECKPOINT)))
        if staged_source is None:
            input_video, video_title = download_youtube_video(
                args.url, output_dir, on_audio=_on_audio if use_early else None, use_cache=True,
                audio_language=selected_audio, light=light_wanted,
                light_out=light_state, route_out=download_route,
                source_evidence=source_evidence if args.highlight_discovery else None, source_short_edge=source_short_edge)
            light_mode = light_state.get("mode") == "light"
            if light_mode:
                print("🪶 Light copy downloaded: full quality comes later, only around the clips.")
    else:
        input_video = args.input
        video_title = os.path.splitext(os.path.basename(input_video))[0]
        # A remote worker's light job: the source sent is the light copy and
        # the API host fetches the windows this run asks for.
        if os.environ.get("LIGHT_SOURCE", "").strip() == "1" and not args.skip_analysis:
            light_mode = light_remote = True
        
        if args.output and not args.skip_analysis:
            # For multi-clip runs, treat --output as an OUTPUT DIRECTORY (create it if needed).
            output_dir = _ensure_dir(args.output)
        else:
            # If output is a directory, use it; if it's a filename, use its directory; else default to input dir.
            if args.output and _is_output_dir(args.output):
                output_dir = _ensure_dir(args.output)
            elif args.output:
                output_dir = os.path.dirname(args.output) or os.path.dirname(input_video)
            else:
                output_dir = os.path.dirname(input_video)

    if staged_source is None and not os.path.exists(input_video):
        print(f"❌ Input file not found: {input_video}")
        exit(1)

    # Quota-wall offer: only the first N minutes were paid for (see
    # cap_source_duration). Must run before anything reads the file.
    if not (args.render_candidates or args.replace_clip) and os.environ.get("MAX_SOURCE_MINUTES", "").strip():
        input_video = cap_source_duration(input_video, os.environ["MAX_SOURCE_MINUTES"],
                                          start_seconds=os.environ.get("SOURCE_START_SECONDS", 0),
                                          exact=exact_range or light_mode)
    elif not (args.render_candidates or args.replace_clip) and os.environ.get("SOURCE_CAP_MINUTES", "").strip():
        # Whole-video metered job: never process more than was reserved.
        def _stamp(path):
            try:
                st = os.stat(path)
                return st.st_size, st.st_mtime_ns
            except OSError:
                return None
        _before = _stamp(input_video)
        input_video = cap_source_duration(input_video, os.environ["SOURCE_CAP_MINUTES"],
                                          safety=True)
        # The cut rewrites the file in place: a new size/mtime means it happened.
        if _stamp(input_video) != _before and globals().get("early") is not None:
            early["invalid"] = True  # its words cover the part that was cut off

    if args.prepare_only:
        import light_source
        with contextlib.suppress(OSError):
            os.remove(os.path.join(output_dir, light_source.HANDLE_FILE))
        if light_mode:
            # The worker gets the light copy; this host keeps what the windows
            # it will ask for are fetched with. With nothing to fetch them
            # with, the worker gets the whole source as before.
            handle = light_state.get("handle")
            if not handle:
                picked = _window_route(args.url, None)
                handle = {"info": picked[0], "proxy": picked[1], "paid": picked[2]} if picked else None
            if not save_light_handle(output_dir, handle, input_video, download_route):
                light_mode = False
                full_video, _t = download_youtube_video(args.url, output_dir, use_cache=True, audio_language=selected_audio)
                full_video = cut_to_reserved(full_video, exact=exact_range or light_mode)
                with contextlib.suppress(OSError):
                    if os.path.abspath(full_video) != os.path.abspath(input_video):
                        os.remove(input_video)
                input_video = full_video
            else:
                print("🪶 Light copy prepared for the worker: it asks for the clip windows later.")
        # The source is on disk as every later stage must see it (downloaded,
        # cut to what was reserved). A remote worker takes it from here
        # (remote_worker.py); the marker is consumed by app.py.
        print(f"SOURCE_READY {input_video}", flush=True)
        _mode = os.environ.get("PREPARE_TRANSCRIPT", "").strip().lower()
        if (_mode in ("1", "cache") and not args.skip_analysis and not args.transcript
                and (not exact_range or os.environ.get("AUTO_CAPTIONS", "1") != "0")):
            prepare_transcript(input_video, output_dir, args.url, _mode, selected_audio)
        if os.environ.get("PREPARE_SCENES", "").strip() == "1" and not args.skip_analysis:
            prepare_scenes(input_video, output_dir)
        sys.exit(0)

    # Layout choice is per SOURCE video, not per clip: one upload and one call
    # instead of one per clip, and the answer is a property of the material
    # ("this is a screencast"), which does not change between its own clips.
    # It runs before any render so the modules are switched on in time.
    def _pick_layout(input_video, frames=None):
        try:
            _cap = cv2.VideoCapture(input_video)
            _fps = _cap.get(cv2.CAP_PROP_FPS) or 30.0
            _duration = int(_cap.get(cv2.CAP_PROP_FRAME_COUNT)) / _fps
            _w = int(_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            _h = int(_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            _cap.release()
            from reframe_v2 import source_already_fits  # imports main back
            # A source already shot vertical has no width to reorganise, and
            # the render passes it through whatever the model says. Asking
            # anyway costs a Gemini call per upload to be ignored.
            if _w and _h and source_already_fits(_w, _h, ASPECT_RATIO):
                print(f"   ↕️  Source is {_w}x{_h} — already vertical, no layout to pick.")
            else:
                layout_picker.pick_and_apply(input_video, _duration, frames=frames)
        except Exception as e:
            print(f"⚠️ Layout choice skipped ({e}) — using the default layout.")

    # Subtitles already burned into the source: trim them off each cut clip so
    # our captions are the only text layer (burned_subtitles.py). Only when we
    # caption at all, and never on a vertical source, which is passed through.
    def _subtitle_band(input_video, frames=None):
        try:
            import burned_subtitles
            _cap = cv2.VideoCapture(input_video)
            _w = int(_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            _h = int(_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            _cap.release()
            from reframe_v2 import source_already_fits
            if not (_w and _h and source_already_fits(_w, _h, ASPECT_RATIO)):
                return burned_subtitles.detect(input_video, frames=frames)
        except Exception as e:
            print(f"⚠️ Burned-in subtitle check skipped ({e}).")
        return None

    want_layout = (staged_source is None and not (args.review_candidates or exact_range)
                   and layout_picker.ENABLED and framing_method == "legacy"
                   and output_format != "horizontal")
    source_subtitle_band = None
    want_subtitle_band = (staged_source is None and not args.skip_analysis and not args.review_candidates
                          and not ((args.render_candidates or args.replace_clip) and framing.gameplay_like(framing_method))
                          and os.environ.get("AUTO_CAPTIONS", "1").strip() != "0")
    # The layout choice and the burned-subtitle check each cost a Gemini
    # round trip: they run beside the transcription (one background thread)
    # and their answer is collected before anything reads it. A light copy is
    # too small for the 12 frames at 1024px the choice is measured on: a
    # light job chooses once its full-quality windows are in (below).
    layout_now = want_layout and not light_mode
    band_now = want_subtitle_band and not light_mode
    _bg_layout_pool = None
    _bg_layout_future = None
    if layout_now or band_now:
        def _run_layout_and_band():
            if layout_now:
                _pick_layout(input_video)
            return _subtitle_band(input_video) if band_now else None
        if args.skip_analysis:
            source_subtitle_band = _run_layout_and_band()   # no transcription to overlap
        else:
            _bg_layout_pool = ThreadPoolExecutor(max_workers=1)
            _bg_layout_future = _bg_layout_pool.submit(_run_layout_and_band)
    source_has_captions = bool(source_subtitle_band)

    # 2. Decision: Analyze clips or process whole?
    if args.skip_analysis:
        print("⏩ Skipping analysis, processing entire video...")
        # --output is documented as "directory or file". When it names a
        # directory we still need a filename: passing the directory through
        # ends up in os.remove() on it further down and dies with EACCES.
        output_file = args.output
        if not output_file or _is_output_dir(output_file):
            output_file = os.path.join(output_dir, f"{video_title}_vertical.mp4")
        source_size = get_video_resolution(input_video) if export_preset == "source" else None
        render_clip(input_video, output_file, output_format, framing_method=framing_method,
                    output_size=export_quality.resolution_size(export_preset, output_format, source_size))
    else:
        if args.render_candidates:
            saved = candidate_review.read(output_dir)
            if not saved or (staged_source is None and saved["source_video"] != os.path.basename(input_video)):
                raise RuntimeError("The saved review or its source is unavailable.")
            clips_data = candidate_review.select(saved, args.render_candidates)
            replay = saved.get("obs_replay") if isinstance(saved.get("obs_replay"), dict) else None
            if replay:
                video_title = "OBS_replay"
            if (staged_source or (replay and replay.get("has_audio"))) and os.environ.get("AUTO_CAPTIONS", "1") != "0":
                requested = [(clip["start"], clip["end"]) for clip in clips_data["shorts"]]
                try:
                    if _complete_review_transcript(saved, output_dir, requested, audio=input_video if replay else None,
                                                   native=True):
                        clips_data["transcript"] = saved["transcript"]
                except (OSError, RuntimeError, ValueError) as exc:
                    print(f"⚠️ Could not transcribe all approved ranges ({type(exc).__name__}). "
                          "Rendering with the captions already saved.", flush=True)
            transcript = clips_data.get("transcript")
            duration = clips_data["source_duration"]
            print("Using the saved candidate review and transcript…")
        elif args.replace_clip:
            import regenerate
            # An earlier replacement that never committed (killed, stopped)
            # gives the delivered clip back first.
            regenerate.restore_pending(output_dir, args.replace_clip)
            clips_data, video_title, duration, replaced_clip = _replacement(args.replace_clip - 1, output_dir, input_video)
            transcript = clips_data.get("transcript")
            if clips_data.get("replacement", {}).get("status") != "replaced":
                print("ℹ️ " + clips_data["replacement"]["message"])
                metadata_file = os.path.join(output_dir, f"{video_title}_metadata.json")
                write_json_atomic(metadata_file, clips_data, indent=2)
                sys.exit(0)
        else:
            # Get duration (needed by both the transcript and the vision path).
            cap = cv2.VideoCapture(input_video)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            cap.release()
            if duration <= 0:
                raise RuntimeError("Could not determine the source video duration.")

            import scene_detection
            scene_detection.use_prepared(output_dir, input_video, duration)

            # Highlight discovery: the hype engine scans the whole recording for
            # chat and streamer hype, transcribes only the best windows and has
            # the clip judge watch them (livestream.hype_review). Transcript-
            # first discovery below is the fallback when nothing stands out.
            hyped = None
            if use_hype and args.review_candidates:
                import hype_judge
                judge_dir = livestream.workspace(output_dir)
                source_offset = float(os.environ.get("SOURCE_START_SECONDS", "0") or 0)
                if args.url:
                    # Live chat this machine recorded for a Twitch VOD (chat_recorder.py).
                    livestream.recorded_chat_for_url(args.url, output_dir, duration, start=source_offset)
                hyped = livestream.hype_review(
                    output_dir, input_video, duration, args.url,
                    transcribe_ranges=partial(transcribe_ranges_job, checkpoint_dir=output_dir),
                    proxy=lambda i, cand: hype_judge.judge_proxy(
                        input_video, judge_dir / f"judge-{i}.mp4", cand["start"], cand["end"]),
                    gameplay=framing.gameplay_like(framing_method),
                    start=source_offset,
                    metadata={"title": video_title, "duration": duration}, viewer_clips=viewer_clips,
                    replay=source_evidence.get("replay"))
            if hyped is not None:
                transcript = hyped["transcript"]
                highlight_signals = hyped["signals"]
                clips_data = {"shorts": hyped["shorts"], "hype": True,
                              "cost_analysis": hyped["cost_analysis"],
                              "performance": hyped["hype_timings"]}
            elif exact_range:
                from transcribe_backends import NoAudioError
                transcript = None
                if os.environ.get("AUTO_CAPTIONS", "1") != "0":
                    transcript = load_transcript_checkpoint(output_dir, input_video, duration)
                    if transcript is None and args.transcript:
                        try:
                            with open(args.transcript) as f:
                                transcript = json.load(f)
                            if not isinstance(transcript, dict) or not transcript.get("segments"):
                                transcript = None
                        except (OSError, ValueError) as e:
                            print(f"⚠️ The supplied transcript could not be read ({type(e).__name__}: {e}); "
                                  "transcribing instead.")
                            transcript = None
                    if transcript is None:
                        try:
                            transcript = transcribe_video(input_video)
                            save_transcript_checkpoint(output_dir, transcript, input_video, duration)
                        except NoAudioError as e:
                            print(f"🔇 {e}")
                        except Exception as e:
                            # Captions are optional on an exact range: the clip
                            # is still made, without them, and the log says why.
                            transcript = None
                            print(f"⚠️ Captions skipped: the speech could not be transcribed "
                                  f"({type(e).__name__}: {str(e)[:200]}).")
                clips_data = {"shorts": [{"start": 0.0, "end": duration,
                                          "video_title_for_youtube_short": video_title[:100]}],
                              "exact_range": True}
            else:
                # 3. Transcribe — unless the video has no audio, in which case fall back
                # to Gemini vision (picks clips from the imagery instead of the speech).
                from transcribe_backends import NoAudioError
                transcript = None
                # Module handover (issue #68): another module already transcribed this
                # exact source with the same backend, so reuse its output. Any problem
                # with the file falls back to transcribing normally rather than failing.
                if args.transcript:
                    try:
                        with open(args.transcript, 'r') as f:
                            transcript = json.load(f)
                        if not transcript.get('segments'):
                            raise ValueError("transcript has no segments")
                        print(f"⏩ Reusing precomputed transcript "
                              f"({len(transcript['segments'])} segments) — skipping transcription.")
                    except Exception as e:
                        print(f"⚠️ Could not use precomputed transcript ({e}) — transcribing normally.")
                        transcript = None
                early_state = globals().get("early")
                if transcript is None and early_state is not None:
                    with early_state["lock"]:
                        early_state["abandoned"] = True  # a late audio would only duplicate work
                        started = early_state["started"]
                    if started and not early_state["invalid"]:
                        early_state["done"].wait()
                        if early_state["transcript"] is not None:
                            transcript = early_state["transcript"]
                            print(f"♻️ Using the transcript made while the video downloaded "
                                  f"({len(transcript['segments'])} segments).")
                            save_transcript_checkpoint(output_dir, transcript, input_video, duration)
                if transcript is None:
                    transcript = load_transcript_checkpoint(output_dir, input_video, duration)
                    if transcript is not None:
                        print(f"♻️ Reusing the transcript from the interrupted run "
                              f"({len(transcript['segments'])} segments) — skipping transcription.")
                # Another job already transcribed this very source (download cache).
                transcript_from_cache = False
                if transcript is None and args.url:
                    import source_cache
                    transcript = (source_cache.fetch_light_transcript if light_mode
                                  else source_cache.fetch_transcript)(args.url, duration, audio_language=selected_audio)
                    if transcript is not None:
                        transcript_from_cache = True
                        save_transcript_checkpoint(output_dir, transcript, input_video, duration)
                if transcript is None:
                    try:
                        transcript = transcribe_video(input_video)
                        save_transcript_checkpoint(output_dir, transcript, input_video, duration)
                    except NoAudioError as e:
                        print(f"🔇 {e} — switching to visual analysis.")
                if transcript is not None and args.url and not transcript_from_cache:
                    # Kept only when this job's source is the cached file, uncut.
                    import source_cache
                    (source_cache.store_light_transcript if light_mode
                     else source_cache.store_transcript)(args.url, duration, transcript, input_video,
                                                        audio_language=selected_audio)

                # Music-only or wordless footage transcribes to a handful of words.
                # Clip it by what is on screen instead, like a video with no audio.
                if transcript is not None and speech_is_sparse(transcript, duration):
                    n_words = sum(len((sg.get("text") or "").split()) for sg in transcript["segments"])
                    print(f"🔇 Only {n_words} word(s) of speech in {duration:.0f}s — "
                          f"switching to visual analysis.")
                    transcript = None

                if args.highlight_discovery:
                    highlight_signals = livestream.collect(
                        output_dir, input_video, duration, args.url,
                        start=float(os.environ.get("SOURCE_START_SECONDS", "0") or 0),
                        metadata={"title": video_title, "duration": duration}, replay=source_evidence.get("replay"),
                        viewer_clips=viewer_clips)
                # 4. Gemini Analysis (transcript-driven, or vision for silent videos)
                try:
                    early_clips = (early_state or {}).get("clips") if early_state else None
                    clips_data = None
                    if visual_scan:
                        clips_data = get_visual_clips(
                            input_video, duration, language=(transcript or {}).get("language") or "en",
                            viewer_clips=viewer_clips, editorial=editorial, transcript=transcript,
                            pool=moment_pool, cache_dir=os.path.join(output_dir, ".analysis"))
                        if clips_data is None and gaming and transcript is not None:
                            print("⚠️ The footage could not be watched. Choosing from what is said instead.")
                    if clips_data is not None or (visual_scan and not (gaming and transcript is not None)):
                        pass
                    elif (transcript is not None and early_clips
                            and transcript is early_state["transcript"]):
                        print("♻️ Using the clips Gemini picked while the video downloaded.")
                        clips_data = early_clips
                    elif transcript is not None:
                        analysis_duration = duration
                        if early_state and transcript is early_state["transcript"]:
                            early_duration = early_state.get("analysis_duration")
                            if early_duration and abs(early_duration - duration) <= 1.0:
                                analysis_duration = early_duration
                        clips_data = get_viral_clips(
                            transcript, analysis_duration, viewer_clips=viewer_clips,
                            editorial=editorial, checkpoint_dir=output_dir,
                            signals=highlight_signals, avoid_segments=sponsor_marks, pool=moment_pool)
                    else:
                        clips_data = get_visual_clips(input_video, duration, viewer_clips=viewer_clips,
                                                      editorial=editorial, pool=moment_pool)
                except ai_usage_refusal() as e:
                    # A spending limit is not a model failure: the user is told
                    # which limit stopped the job, not "no usable clips".
                    sys.exit(f"❌ {e}")

        if not clips_data or 'shorts' not in clips_data:
            # Deliberately fail instead of reframing the whole video: that path
            # wrote no metadata.json, so app.py marked the job failed anyway
            # (app.py:1087) after burning GPU on a render nobody could see.
            raise RuntimeError(
                "Clip detection failed — the AI model did not return usable clips for this video.")
        else:
            if light_mode:
                if light_remote:
                    import light_source
                    light_windows = wait_for_remote_windows(
                        output_dir, light_source.plan_windows(clips_data['shorts'], duration))
                    if light_windows is None:
                        # The worker hands the job back: the API host runs it
                        # with the whole source (worker.py, no_source).
                        print("LIGHT_WINDOWS_UNAVAILABLE", flush=True)
                        sys.exit(75)
                else:
                    light_windows = fetch_light_windows(
                        args.url, light_state.get("handle"), input_video, clips_data['shorts'],
                        duration, output_dir, route=download_route, offset=reserved_offset())
                if light_windows is None:
                    # Whatever went wrong, the job renders as it always did:
                    # the whole source, cut to what was reserved.
                    light_mode = False
                    full_video, _t = download_youtube_video(args.url, output_dir, use_cache=True, audio_language=selected_audio)
                    # Match the exact source clock used to select the light-copy clips.
                    full_video = cut_to_reserved(full_video, exact=True)
                    with contextlib.suppress(OSError):
                        if os.path.abspath(full_video) != os.path.abspath(input_video):
                            os.remove(input_video)
                    input_video = full_video
                    if want_layout:
                        _pick_layout(input_video)
                    if want_subtitle_band:
                        source_subtitle_band = _subtitle_band(input_video)
                else:
                    win_paths = [w["file"] for w in light_windows.windows]
                    win_paths = [os.path.join(output_dir, p) for p in win_paths]
                    frames = None
                    if want_layout or want_subtitle_band:
                        frames = layout_picker.sample_frames_across(win_paths)
                    if want_layout:
                        _pick_layout(win_paths[0], frames=frames)
                    if want_subtitle_band:
                        source_subtitle_band = _subtitle_band(win_paths[0], frames=frames)

            if _bg_layout_future is not None:
                # The background layout choice and subtitle check: collected
                # before the band is read (and cleared for gameplay) below.
                try:
                    source_subtitle_band = _bg_layout_future.result()
                except Exception as e:
                    print(f"⚠️ Background layout/subtitle check failed: {type(e).__name__}: {e}")
                finally:
                    _bg_layout_pool.shutdown(wait=False)
                    _bg_layout_future = None
                    _bg_layout_pool = None
            source_has_captions = bool(source_subtitle_band)
            if framing.gameplay_like(framing_method) or hook_grounding.screen_video():
                source_subtitle_band = None
            # Save metadata. Silent videos have no transcript → no subtitles,
            # which is correct (there's no speech to caption).
            clips_data['transcript'] = transcript or {"language": "none", "segments": []}
            # The clip editor's re-render path needs to find the source video
            # again and reproduce the render settings, so record both. The
            # basename is enough — the file sits in the job dir (URL jobs with
            # --keep-original) or in uploads/ (upload jobs).
            clips_data['source_video'] = os.path.basename(input_video) if input_video else None
            if highlight_signals is not None:
                clips_data["signals"] = highlight_signals
            if light_mode:
                clips_data['light_source'] = True
            clips_data['output_format'] = output_format
            # What a later check of an edited clip measures it against.
            clips_data['generation'] = {"limits": None if exact_range else list(viral_edit.length_limits()),
                                        "rights": os.environ.get(campaigns.RIGHTS_OPTION) or None}
            clips_data['framing_method'] = framing_method
            if editorial and not (args.render_candidates or args.replace_clip) and not clips_data.get("hype"):
                proposed = clips_data["shorts"]
                clips_data["shorts"] = candidate_review.assess(
                    input_video, proposed, transcript, duration,
                    gameplay=gaming or framing.gameplay_like(framing_method), manual_review=args.review_candidates,
                    signals=highlight_signals, limit=wanted_clips if automatic else None)
                if automatic:
                    import gaming_moments
                    import regenerate
                    # The moments found but never checked: a clip that fails,
                    # or that the user replaces, takes the next one of these
                    # instead of a new watch of the footage.
                    clips_data["reserve"] = regenerate.reserve(proposed, clips_data["shorts"])
                    dropped = dict(clips_data.pop("dropped", None) or {})
                    verdicts = [a for a in (c.get("assessment") for c in proposed) if a]
                    refused = sum(a["checked"] and a["verdict"] != "supported" and a.get("reason") not in ("mixed", "uncertain")
                                  for a in verdicts)
                    mixed = sum(a.get("reason") == "mixed" for a in verdicts)
                    unsure = sum(a.get("reason") == "uncertain" for a in verdicts)
                    if refused:
                        dropped["unsupported"] = refused
                    if mixed:
                        dropped["mixed"] = mixed
                    if unsure:
                        dropped["uncertain"] = unsure
                    low, high = clip_duration_bounds()
                    clips_data["selection"] = gaming_moments.report(
                        wanted_clips, len(clips_data["shorts"]),
                        clips_data.pop("considered", None) or len(proposed), dropped, low, high)
                    if clips_data["selection"].get("message"):
                        print("ℹ️ " + clips_data["selection"]["message"])
            if args.review_candidates:
                if moment_brief:
                    clips_data["moment_brief"] = moment_brief
                clips_data["source_duration"] = duration
                clips_data["source_offset"] = float(os.environ.get("SOURCE_START_SECONDS", "0") or 0)
                candidate_review.write(output_dir, clips_data)
                print(f"Candidate review ready. {len(clips_data['shorts'])} moment(s) to review.")
                sys.exit(0)
            caption_transcript = transcript
            from caption_vocabulary import OPTION, correct_transcript, parse_option
            if transcript and (vocabulary_option := os.environ.get(OPTION)):
                caption_transcript, corrected = correct_transcript(transcript, parse_option(vocabulary_option))
                if corrected:
                    clips_data['transcript'] = caption_transcript
                    label = "correction" if corrected == 1 else "corrections"
                    print(f"Applied {corrected} saved caption {label}.")
            if source_subtitle_band:
                clips_data['source_subtitle_band'] = source_subtitle_band
            metadata_file = os.path.join(output_dir, f"{video_title}_metadata.json")
            if not clips_data['shorts']:
                clips_data["no_highlights"] = True
                write_json_atomic(metadata_file, clips_data)
                clear_transcript_checkpoint(output_dir)
                print("No moments with a clear payoff were found.")
                sys.exit(0)
            print(f"🔥 Found {len(clips_data['shorts'])} clips!")
            if not args.replace_clip:  # a replacement commits only once its clip is rendered
                write_json_atomic(metadata_file, clips_data, indent=2)
                print(f"   Saved metadata to {metadata_file}")

            def _fused_declined(clip):
                """Why the fused GPU pass cannot make this clip, or None."""
                if framing_method != "legacy":
                    return f"framing {framing_method}"
                if exact_range:
                    return "exact range"
                if export_preset:
                    return "export size"
                if generation_look != "original" or generation_intro:
                    return "look or intro"
                if generation_endcard or generation_campaign:
                    return "end card or campaign"
                if generation_captions is not None:
                    return "caption preset"
                if source_has_captions or (clip.get("assessment") or {}).get("source_captions"):
                    return "captions in the source"
                if caption_transcript is not transcript:
                    return "captions from another transcript"
                return None

            def _try_fused_gpu_clip(i, clip, src_for_clip, clip_ss, clip_to, clip_final_path):
                """Single-pass GPU pipeline:
                1) `osrender analyze` (1 NVDEC pass directly on source [ss, to]) +
                   parallel audio-only loudnorm extract
                2) TransNetV2 + memoized MediaPipe + trajectory in RAM (zero extra decodes)
                3) Projected hook placement (zero OpenCV/MediaPipe on reframed clip)
                4) `osrender` fused 1-pass (direct seek + CUDA reframe + hook + libass +
                   watermark + audio mux + parallel dual-NVENC -> clean + burned MP4s)
                Returns True when the clip is completely finished & announced,
                or False to fall back seamlessly to the standard cut_clip pipeline.
                """
                if (output_format != "vertical"
                        or source_subtitle_band
                        or os.environ.get("GPU_FUSED", "1").strip() == "0"
                        or os.environ.get("PRO_MODE", "off").strip().lower() == "auto"):
                    return None
                # The fused pass draws the reframe, the default hook and
                # captions and the free mark, nothing else: a clip that needs
                # any other layer (a framing other than legacy, an exact
                # range, an export size, a look, an intro, an end card or a
                # campaign, a caption preset, captions already in the source
                # or from another transcript) takes the normal path.
                why = _fused_declined(clip)
                if why:
                    print(f"   Clip {i+1}: fused GPU render skipped ({why}).")
                    return None
                import ffmpeg_utils
                import gpu_analyze
                import gpu_burn
                import gpu_render
                import hooks
                import layout_ranges as _layouts
                import punch_in
                import reframe_v2
                import watermarked

                if not (gpu_analyze.usable(src_for_clip) and gpu_render.usable(src_for_clip)):
                    return None

                start, end = clip['start'], clip['end']
                try:
                    cut_max_fps = float(os.environ.get("CUT_MAX_FPS", "0") or 0)
                except ValueError:
                    cut_max_fps = 0.0

                audio_tmp = os.path.join(
                    output_dir, f".aud_{i}_{uuid.uuid4().hex[:8]}.m4a")
                hook_png = None
                audio_pool = ThreadPoolExecutor(max_workers=1)
                audio_future = audio_pool.submit(
                    ffmpeg_utils.extract_audio_clip, src_for_clip, audio_tmp, clip_ss, clip_to)
                analysis = None
                try:
                    t_fused = time.time()
                    analysis = gpu_analyze.analyze_clip(
                        src_for_clip, clip_ss, clip_to,
                        max_fps=cut_max_fps, stride=DETECT_STRIDE)
                    if analysis is None:
                        return None

                    audio_for_plan = audio_future.result() if punch_in.ENABLED else None
                    plan = reframe_v2.plan_from_analysis(
                        analysis, ASPECT_RATIO, audio_path=audio_for_plan)
                    if plan is None:
                        return None

                    # Write layout ranges sidecar & check if hook grounding is needed.
                    _layouts.write(clip_final_path, plan["layout_entries"])
                    clip['layout_ranges'] = _layouts.read(clip_final_path)
                    if hook_grounding.wanted(clip['layout_ranges'], end - start):
                        return None

                    out_w, out_h = plan["out_w"], plan["out_h"]
                    split_ranges = _layouts.split_ranges(clip['layout_ranges'])
                    want_hook = (os.environ.get("AUTO_HOOK") == "1"
                                 and bool((clip.get('viral_hook_text') or '').strip()))
                    want_mark = (os.environ.get("WATERMARK") == "1"
                                 and os.path.exists(watermark_logo_path()))

                    # Plan captions (.ass) without encoding
                    cap_plan = auto_caption_clip(
                        clip_final_path, transcript, start, end,
                        split_ranges=split_ranges, plan_only=True)
                    ass_spec = None
                    if cap_plan:
                        vf, gen_id, ass_path = cap_plan
                        parsed_ass = gpu_burn.parse_ass(vf)
                        if parsed_ass is None:
                            return None
                        ass_spec = {"file": parsed_ass[0], "fonts_dir": parsed_ass[1]}

                    # Plan hook overlay using projected faces (zero OpenCV / MediaPipe!)
                    hook_spec = None
                    hooked_path = None
                    hook_cfg = None
                    hook_plan = None
                    if want_hook:
                        hook_text = (clip.get('viral_hook_text') or '').strip()
                        hook_style = os.environ.get("AUTO_HOOK_STYLE", "pill")
                        if hook_style not in hooks.HOOK_STYLES:
                            hook_style = "pill"
                        try:
                            hook_secs = float(os.environ.get("AUTO_HOOK_SECONDS", "5"))
                        except ValueError:
                            hook_secs = 5.0
                        proj_faces = analysis.project_faces_for_hook(
                            plan["plan_scenes"], out_w, out_h, 0.0, hook_secs)
                        hook_plan = hooks.plan_hook_overlay(
                            hook_text, out_w, out_h,
                            stem=os.path.splitext(os.path.basename(clip_final_path))[0],
                            position="auto", duration=hook_secs, style=hook_style,
                            layout_ranges=clip['layout_ranges'],
                            has_captions=bool(cap_plan),
                            precomputed_faces=proj_faces)
                        hook_png = hook_plan["img_path"]
                        hooked_path = os.path.join(
                            output_dir, f"hooked_{int(time.time())}_{os.path.basename(clip_final_path)}")
                        hook_spec = {
                            "image": hook_png,
                            "x": int(hook_plan["x"]),
                            "y": int(hook_plan["y"]),
                            "until": float(hook_secs) if hook_secs else None,
                        }
                        hook_cfg = {
                            "text": hook_text, "style": hook_style, "position": "auto",
                            "duration_seconds": hook_secs,
                        }
                        if hook_plan.get("y_frac") is not None:
                            hook_cfg["y"] = hook_plan["y_frac"]

                    # Plan watermark (in-process PNG via libswscale in osrender)
                    mark_spec = None
                    if want_mark:
                        parsed_mark = gpu_burn.parse_mark(watermark_filter, out_w, out_h)
                        if parsed_mark is None:
                            return False
                        _chain, mx, my = parsed_mark
                        mark_spec = {
                            "image": watermark_logo_path(),
                            "scale_w": max(80, int(out_w * WATERMARK_WIDTH_RATIO)),
                            "opacity": float(WATERMARK_OPACITY),
                            "x": int(mx),
                            "y": int(my),
                            "until": None,
                        }

                    # Determine exact output files matching legacy naming conventions
                    burn_outputs = [{"stage": "clean", "path": clip_final_path}]
                    hook_lazy = bool(hook_spec and cap_plan and hooks.LAZY)
                    clean_lazy = bool(want_mark and cap_plan and clean_twin.lazy())
                    captioned_path = None
                    marked_path = None

                    if hook_spec and not hook_lazy:
                        burn_outputs.append({"stage": "hook", "path": hooked_path})

                    if cap_plan:
                        base_for_subs = hooked_path if hook_spec else clip_final_path
                        captioned_path = os.path.join(
                            output_dir, f"subtitled_{gen_id}_{os.path.basename(base_for_subs)}")
                        if not clean_lazy:
                            burn_outputs.append({"stage": "ass", "path": captioned_path})
                        if want_mark:
                            marked_path = os.path.join(
                                output_dir, watermarked.marked_name(captioned_path))
                            burn_outputs.append({"stage": "mark", "path": marked_path})
                    elif want_mark:
                        base_for_mark = hooked_path if hook_spec else clip_final_path
                        marked_path = os.path.join(
                            output_dir, watermarked.marked_name(base_for_mark))
                        burn_outputs.append({"stage": "mark", "path": marked_path})

                    burn_cfg = {"outputs": burn_outputs}
                    if hook_spec:
                        burn_cfg["hook"] = hook_spec
                    if ass_spec:
                        burn_cfg["ass"] = ass_spec
                    if mark_spec:
                        burn_cfg["mark"] = mark_spec

                    audio_ready = audio_for_plan if punch_in.ENABLED else audio_future.result()

                    ok = gpu_render.render_fused(
                        src_for_clip,
                        plan["plan_scenes"],
                        out_w, out_h, plan["fps"],
                        plan["expected_frames"],
                        ss_clip=clip_ss,
                        to_clip=clip_to,
                        keep_every=analysis.keep_every,
                        audio_input=audio_ready,
                        burn=burn_cfg,
                    )
                    if not ok:
                        return False

                    # Persist lazy recipes identically to hooks.add_hook_to_video / clean_twin
                    if hook_lazy and hook_plan:
                        hooks._write_recipe(
                            hooked_path, clip_final_path, hook_png,
                            hook_plan["x"], hook_plan["y"], hook_cfg["duration_seconds"])
                    if clean_lazy and cap_plan:
                        clean_twin.write_recipe(
                            captioned_path,
                            hooked_path if hook_spec else clip_final_path,
                            cap_plan[2])
                    if hook_cfg is not None:
                        clip['auto_hook'] = hook_cfg
                    # Pro-mode suggestion check (fast, runs only if PRO_MODE=suggest)
                    if os.environ.get("PRO_MODE", "off").strip().lower() == "suggest":
                        pro_clip(clip_final_path, clip, transcript)

                    served = marked_path or captioned_path or hooked_path or clip_final_path
                    print(f"   ⏱️ Fused clip {i+1} total: {time.time() - t_fused:.2f}s")
                    print(f"   ✅ Clip {i+1} ready: {clip_final_path}")
                    return served
                except Exception as e:
                    print(f"   ⚠️ Fused GPU path error ({type(e).__name__}: {e}); falling back")
                    return None
                finally:
                    if analysis is not None:
                        analysis.close()
                    audio_pool.shutdown(wait=False)
                    for tmpf in (audio_tmp, hook_png):
                        if tmpf and os.path.exists(tmpf):
                            try:
                                os.remove(tmpf)
                            except OSError:
                                pass

            # 5. Process clips in parallel: each worker cuts + renders one
            # clip. Renders are mostly ffmpeg subprocesses (parallelize well);
            # detector inference is serialized internally via DETECT_LOCK.
            def _single_pass_layers(clip, i, clip_filename, source_path, *, exact_range, start, end):
                """viral_edit's ``layers`` for this clip (single_pass.py), or None
                when its hook, captions and campaign are layered pass by pass."""
                import single_pass
                import gpu_burn
                campaign_spec = generation_endcard["campaign"] if campaigns.is_layer(generation_endcard) else None
                ok, why = single_pass.eligible(
                    look=generation_look, intro=generation_intro,
                    free_mark=os.environ.get("WATERMARK") == "1",
                    gpu_burn=gpu_burn.usable(source_path))
                if ok and generation_endcard and not campaign_spec:
                    ok, why = False, "the end card is drawn by its own pass"
                if not ok:
                    if single_pass.enabled():
                        print(f"   Clip {i+1} is layered pass by pass: {why}.")
                    return None

                def layers(ctx):
                    if (not exact_range and not clip.get("assessment")
                            and hook_grounding.wanted(ctx["ranges"], end - start)):
                        return None  # the hook is rewritten from the rendered frames first
                    from subtitles import GAMEPLAY_CAPTION_STYLE, STREAM_CAPTION_STYLE
                    import recut as _recut
                    import viral_edit as _viral
                    words = None
                    if caption_transcript and not (source_has_captions
                                                   or (clip.get("assessment") or {}).get("source_captions")):
                        words = _recut.virtual_transcript(caption_transcript, ctx["segments"])
                    style = (generation_captions if generation_captions is not None
                             else STREAM_CAPTION_STYLE if not exact_range and any(_viral.options().values())
                             else GAMEPLAY_CAPTION_STYLE)
                    hook_text = (clip.get("viral_hook_text") or "").strip()
                    if exact_range or os.environ.get("AUTO_HOOK") != "1":
                        hook_text = None
                    return single_pass.plan(
                        ctx, directory=output_dir, canonical_name=clip_filename, clip=clip,
                        plan_captions=auto_caption_clip, hook_settings=hook_settings, hook_text=hook_text,
                        caption_words=words, caption_style=style, campaign=campaign_spec)
                return layers

            def _process_one_clip(i, clip):
                clip['framing_method'] = framing_method
                if clip.get('pro_before'):
                    # A retry of a clip whose first attempt got as far as pro
                    # mode: start again from the range Gemini picked.
                    import pro_mode
                    clip.update(pro_mode.restore(clip))
                if clip.get("skip") and not (framing.gameplay_like(framing_method) and output_format != "horizontal"):
                    # Only the edit render plays a condensed moment's jump cut:
                    # elsewhere it keeps its payoff and as much run-up as fits.
                    import viral_edit as _viral_len
                    longest = _viral_len.length_limits()[1]
                    clip.pop("skip")
                    if longest:
                        clip["start"] = round(max(clip["start"], clip["end"] - longest + 0.05), 3)
                start = clip['start']
                end = clip['end']
                print(f"\n🎬 Processing Clip {i+1}: {start}s - {end}s")
                print(f"   Title: {clip.get('video_title_for_youtube_short', 'No Title')}")

                clip_filename = f"{video_title}_clip_{i+1}.mp4"
                clip_temp_path = os.path.join(output_dir, f"temp_{clip_filename}")
                clip_final_path = os.path.join(output_dir, clip_filename)

                try:
                    source_path, source_start, source_end = input_video, start, end
                    if staged_source:
                        candidate_id = clip["preview_slot"]
                        span, byte_count = staged_source.section(output_dir, candidate_id, start, end, preview=False)
                        source_path, source_start, source_end = str(span.path), span.local(start), span.local(end)
                        clip["source_span"] = {"id": candidate_id, "offset": span.offset, "end": span.end}
                        print(f"   Source range {candidate_id}: {byte_count} bytes transferred for final rendering.")
                    elif light_windows is not None:
                        located = light_windows.locate(start, end)
                        if located is None:
                            raise RuntimeError(f"clip {start}-{end}s is outside the fetched windows")
                        source_path, window_start = located
                        source_start, source_end = start-window_start, end-window_start
                    output_size = None
                    source_media = None
                    if export_preset:
                        source_media = export_quality.inspect(source_path)
                        source_size = export_quality.oriented_size(export_quality.video_track(source_media))
                        output_size = export_quality.resolution_size(export_preset, output_format, source_size)
                        clip["export_resolution"] = {
                            "preset": export_preset, "width": output_size[0], "height": output_size[1],
                            "source_width": source_size[0], "source_height": source_size[1],
                            "upscaled": 0 < min(source_size) < min(output_size),
                        }
                    # The fused GPU pass (one decode: reframe, hook, captions,
                    # mark) when this host has it and the clip needs nothing
                    # more; anything else, or any failure, renders below.
                    fused_served = _try_fused_gpu_clip(
                        i, clip, source_path, source_start, source_end, clip_final_path)
                    if fused_served:
                        print(f"CLIP_READY {i} {os.path.basename(fused_served)}")
                        return True
                    # Layer order: the canonical reframe stays CLEAN, the hook
                    # is a derived hooked_ file, captions go last on top of
                    # whichever is current, and on the free plan the served
                    # file is a wm_ copy of that final (mark_delivery). The
                    # mark used to ride the reframe encode, which made it
                    # permanent: paying could not remove it from clips already
                    # made. Each worker writes only its own clip dict, so the
                    # re-dump after the pool is race-free.
                    edited = None
                    if output_format == "horizontal" and output_size:
                        from reframe_v2 import render_landscape_range

                        success = render_landscape_range(source_path, clip_final_path, source_start, source_end,
                                                         output_size=output_size)
                    elif framing.gameplay_like(framing_method) and output_format != "horizontal":
                        aspect = 1.0 if output_format == "square" else ASPECT_RATIO
                        hype = clip.get("hype") if isinstance(clip.get("hype"), dict) else {}
                        try:
                            # Layout (streamer stack or full picture) plus the
                            # cold open, punch-in, dead-air cuts, emoji and
                            # sound effects, in one encode (viral_edit.py).
                            import viral_edit
                            settings = (dict.fromkeys(viral_edit.options(), False) if exact_range
                                        else viral_edit.options((clip.get("moment") or {}).get("kind")))
                            render_args = dict(
                                aspect=aspect, start=start, end=end,
                                origin=start - source_start, transcript=transcript,
                                peak_hint=hype.get("peak") or (clip.get("moment") or {}).get("payoff"),
                                layout=framing_method,
                                laughing=bool(((hype.get("signals") or {}).get("streamer") or {}).get("laughing")),
                                workdir=output_dir, settings=settings, signals=hype.get("signals"),
                                ratings=(clip.get("assessment") or {}).get("ratings"), output_size=output_size,
                                jumps=[] if exact_range else [tuple(j) for j in clip.get("skip") or ()])
                            layers = _single_pass_layers(clip, i, clip_filename, source_path, exact_range=exact_range,
                                                         start=start, end=end)
                            if layers:
                                try:
                                    edited = viral_edit.render(source_path, clip_final_path, layers=layers, **render_args)
                                except Exception as e:
                                    # The layers must never cost the clip: render it
                                    # alone and layer it pass by pass, as before.
                                    print(f"   ⚠️ Single-pass render failed ({type(e).__name__}: {str(e)[:200]}); "
                                          "rendering the clip and its layers one pass at a time.")
                                    edited = None
                            if not edited:
                                edited = viral_edit.render(source_path, clip_final_path, **render_args)
                            success = True
                        except Exception as e:
                            # The edit must never cost the clip: the plain
                            # gameplay render is the proven path.
                            print(f"   ⚠️ Viral edit failed ({type(e).__name__}: {str(e)[:200]}); "
                                  "rendering the plain gameplay layout.")
                            from reframe_v2 import render_gameplay_range
                            plain_start = source_start
                            if clip.get("skip") and not exact_range:
                                # This render cannot jump: the payoff and as
                                # much run-up as fits, never the whole moment.
                                import viral_edit as _viral_plain
                                longest = _viral_plain.length_limits()[1]
                                clip.pop("skip")
                                if longest:
                                    plain_start = max(source_start, source_end - longest + 0.05)
                                    clip["start"] = start = round(start + (plain_start - source_start), 3)
                            success = render_gameplay_range(source_path, clip_final_path, aspect,
                                                            plain_start, source_end, output_size=output_size)
                        if edited:
                            clip["viral_edit"] = {key: edited[key] for key in (
                                "layout", "teaser", "peak", "peak_out", "cuts", "emoji", "sfx", "duration")}
                            clip["viral_edit"]["segments"] = [segment.copy() for segment in edited["segments"]]
                            clip["composition"] = edited.get("composition")
                            if edited["teaser"] or edited["cuts"]:
                                # The editor opens the edited timeline like a recut.
                                clip["recipe"] = {"segments": edited["segments"],
                                                  "canonical_range": {"start": start, "end": end}}
                    else:
                        success = False
                        if staged_source and framing_method == "fit" and output_format != "horizontal":
                            from reframe_v2 import render_fit_range
                            aspect = 1.0 if output_format == "square" else ASPECT_RATIO
                            try:
                                success = render_fit_range(source_path, clip_final_path, aspect, source_start, source_end,
                                                           output_size=output_size)
                            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                                print(f"   Direct Fit render failed ({type(exc).__name__}). Retrying after cutting the range.")
                        if not success:
                            cut_clip(source_path, clip_temp_path, source_start, source_end, i + 1)
                            import scene_detection
                            scene_detection.register_clip(clip_temp_path, start)
                            success = render_clip(clip_temp_path, clip_final_path, output_format,
                                                  subtitle_band=source_subtitle_band,
                                                  framing_method=framing_method, output_size=output_size)
                    if success:
                        print(f"   🎞️ Clip {i+1} framed")
                    deliver_path = clip_final_path
                    # Which stretches were stacked (SPLIT): captions go on the
                    # seam there, and /api/subtitle needs it again later.
                    import layout_ranges as _layouts
                    clip['layout_ranges'] = _layouts.read(clip_final_path)
                    # The hook was written from the transcript alone. When the
                    # render put this clip's meaning on the screen, rewrite hook
                    # and title from three of its frames BEFORE burning them.
                    if (success and not exact_range and not clip.get("assessment")
                            and hook_grounding.wanted(clip['layout_ranges'], end - start)):
                        hook_grounding.reground(clip_final_path, clip, transcript, start, end)
                    captioned = None
                    # Pro mode replaces the file the hook and the captions go
                    # on, and the timeline they are laid on (its cuts); the
                    # canonical reframe stays, it is the clip's normal mode.
                    base_path, words, w_start, w_end = clip_final_path, caption_transcript, start, end
                    if success:
                        deliver_path = base_path = video_looks.generation_copy(clip_final_path, clip, generation_look)
                    if edited:
                        # Captions, hook and the export check follow the edit.
                        import recut as _recut
                        words = _recut.virtual_transcript(caption_transcript, edited["segments"]) if caption_transcript else None
                        w_start, w_end = 0.0, edited["duration"]
                    cap_style = None
                    gameplay = framing.gameplay_like(framing_method) or any(
                        span["layout"] in ("gameplay", "stack") for span in clip["layout_ranges"])
                    if gameplay:
                        from subtitles import GAMEPLAY_CAPTION_STYLE, STREAM_CAPTION_STYLE
                        import viral_edit as _viral
                        cap_style = (STREAM_CAPTION_STYLE if edited and not exact_range and any(_viral.options().values())
                                     else GAMEPLAY_CAPTION_STYLE)
                        if source_has_captions or (clip.get("assessment") or {}).get("source_captions"):
                            words = None
                            print(f"   Clip {i+1} keeps its source captions.")
                    fused = (edited or {}).get("layers")
                    if fused:
                        print(f"   🧩 Clip {i+1}: hook, captions and campaign layers rendered in the same pass.")
                        if fused["hook_config"]:
                            deliver_path, clip['auto_hook'] = fused["hooked"], fused["hook_config"]
                        captioned = fused["captioned"]
                    pro = pro_clip(base_path, clip, caption_transcript) if success and not (gameplay or exact_range) else None
                    if pro:
                        deliver_path = base_path = pro[0]
                        words, w_start, w_end = pro[1:]
                        cap_style = clip.get('caption_style')
                    if generation_captions is not None:
                        cap_style = generation_captions
                    split_ranges = _layouts.split_ranges(clip['layout_ranges'])
                    if success and not fused and not exact_range and os.environ.get("AUTO_HOOK") == "1":
                        # Captions ride the hook's ffmpeg (one decode, two
                        # outputs) when both are on; see auto_hook_clip.
                        plan = None
                        if (clip.get('viral_hook_text') or '').strip():
                            plan = auto_caption_clip(base_path, words, w_start, w_end,
                                                     split_ranges=split_ranges, plan_only=True,
                                                     style=cap_style)
                        hooked = auto_hook_clip(base_path, clip, captions=plan,
                                                mark=os.environ.get("WATERMARK") == "1")
                        if hooked:
                            deliver_path, clip['auto_hook'] = hooked
                            captioned = clip['auto_hook'].pop("_captioned", None)
                    if success:
                        if not captioned and not fused:
                            captioned = auto_caption_clip(
                                deliver_path, words, w_start, w_end,
                                split_ranges=split_ranges,
                                mark=os.environ.get("WATERMARK") == "1",
                                style=cap_style)
                        if captioned and generation_captions is not None:
                            clip["caption_style"] = generation_captions.copy()
                        served = captioned or deliver_path
                        export_seconds = body_seconds = w_end - w_start
                        if generation_campaign:
                            clip["campaign"] = generation_campaign
                            for field in ("video_description_for_tiktok", "video_description_for_instagram"):
                                clip[field] = campaigns.caption(
                                    clip.get(field) or clip.get("video_title_for_youtube_short"), generation_campaign["settings"])
                        if generation_intro or generation_endcard:
                            import watermarked
                            body = os.path.join(os.path.dirname(served), watermarked.clean_name(os.path.basename(served)))
                            if not os.path.isfile(body):
                                clean_twin.materialize(os.path.dirname(body), os.path.basename(body))
                            served = body
                        if generation_intro:
                            served = str(media_library.prepend_intro(served, generation_intro))
                            clip["intro_id"] = generation_intro
                            clip["intro_duration"] = intro_seconds
                            export_seconds += intro_seconds
                        if generation_endcard:
                            if fused and fused["export"]:
                                served = fused["export"]
                            else:
                                served = str(endcard.append(served, generation_endcard))
                            clip["endcard"] = dict(generation_endcard)
                            export_seconds += generation_endcard["duration"]
                        if os.environ.get("WATERMARK") == "1":
                            served = mark_delivery(served)
                        verify_export = (output_size is not None or args.render_candidates or args.replace_clip
                                         or os.environ.get("CLIP_QA") == "1"
                                         or os.environ.get("HIGHLIGHT_VALIDATE_EXPORTS") == "1")
                        verify_composition = output_format != "horizontal" and os.environ.get("COMPOSITION_CHECK", "1") != "0"
                        inspected_export = None
                        expected_fps = None
                        if verify_composition or verify_export:
                            from ffmpeg_utils import cut_rate_filter

                            if source_media is None:
                                try:
                                    source_media = export_quality.inspect(source_path)
                                except (OSError, ValueError, subprocess.SubprocessError):
                                    source_media = {}
                            audio_expected = staged_source is not None or any(
                                s.get("codec_type") == "audio" for s in source_media.get("streams", []))
                            source_fps = export_quality.frame_rate(export_quality.video_track(source_media)) or 0
                            if staged_source is not None:
                                source_fps = max(source_fps, staged_source.summary.get("fps") or 0)
                            if source_fps >= 48 and not cut_rate_filter(source_path):
                                expected_fps = source_fps
                        if verify_composition:
                            # The delivered file, not the plan: size, square
                            # pixels, sync, and the same face shown twice.
                            import composition_check
                            clip["composition"] = composition_check.verify(
                                served, expected_duration=export_seconds, output_format=output_format,
                                audio_expected=audio_expected, planned=clip.get("composition"),
                                expected_fps=expected_fps, expected_size=output_size)
                            inspected_export = clip["composition"].pop("export", None) or {}
                            clip["needs_review"] = clip["composition"]["needs_review"]
                            if clip["needs_review"]:
                                print(f"   🔎 Clip {i+1} needs a look before posting: "
                                      + ", ".join(clip["composition"]["review_reasons"]))
                        if verify_export:
                            if not inspected_export or "valid" not in inspected_export:
                                inspected_export = export_quality.validate(
                                    served, expected_duration=export_seconds, output_format=output_format,
                                    audio_expected=audio_expected, expected_fps=expected_fps, expected_size=output_size)
                            clip["quality"] = inspected_export
                            if not clip["quality"]["valid"]:
                                print(f"   ❌ Clip {i+1} failed validation. " + " ".join(clip["quality"]["issues"]))
                                return False
                        if os.environ.get("CLIP_QA") == "1":
                            import clip_qa
                            clip["qa"] = clip_qa.check(
                                served, output_format=output_format, body_seconds=body_seconds,
                                intro_seconds=intro_seconds if generation_intro else 0.0,
                                limits=(None, None) if exact_range else viral_edit.length_limits(), expected_size=output_size,
                                audio_expected=bool(audio_expected), campaign=generation_campaign,
                                body=os.path.join(os.path.dirname(served), endcard.body_name(os.path.basename(served))),
                                caption=clip.get("video_description_for_tiktok"), rights=os.environ.get(campaigns.RIGHTS_OPTION),
                                clip=clip)
                            clip["tiers"] = clip_qa.tiers(clip)
                            faults = [row["label"] for row in clip["qa"]["checks"] if row["status"] in ("fail", "warn")]
                            yours = sum(row["status"] == "manual" for row in clip["qa"]["checks"])
                            print(f"   🧪 Clip {i+1} checks: " + ("file checks passed" if not faults else "look at " + "; ".join(faults))
                                  + (f"; {yours} for you to check" if yours else ""))
                        print(f"   ✅ Clip {i+1} ready: {clip_final_path}")
                        # Hand the API the file to actually serve for this clip.
                        # Without it the status poller guesses the clean reframe
                        # name, so a job in flight showed every clip stripped of
                        # its hook and captions until the WHOLE job finished and
                        # the result got rebuilt through _canonical_clip_file.
                        # Printed only after the full chain (reframe, watermark,
                        # hook, captions) so the file is complete when it is
                        # announced, never one that ffmpeg is still writing.
                        print(f"CLIP_READY {i} {os.path.basename(served)}")
                    return success
                finally:
                    if os.path.exists(clip_temp_path):
                        os.remove(clip_temp_path)

            # Pre-warm TransNetV2 + YOLO on GPU once before the clip worker pool
            # starts so 6 parallel threads never pile up behind cold weight loads.
            if os.environ.get("GPU_FUSED", "1").strip() != "0":
                try:
                    import scene_detection as _sd_warm
                    _sd_warm.warm_model()
                except Exception as e:  # noqa: BLE001 - a cold start is only slower
                    print(f"⚠️ Scene model warm-up skipped: {type(e).__name__}: {e}")
                try:
                    warm_person_detector()
                except Exception as e:  # noqa: BLE001 - a cold start is only slower
                    print(f"⚠️ YOLO warm-up skipped: {type(e).__name__}: {e}")

            # 6, not 3: measured side by side on the GPU host at load 48-67, a 7-clip
            # job finished 16% sooner with the same CPU, and the peak VRAM stayed
            # at 12 GB of 20 (bench, 25-sep-2026).
            clip_workers = max(int(os.environ.get("CLIP_WORKERS", "") or default_clip_workers()), 1)
            if source_short_edge:
                clip_workers = 1
            if staged_source:
                clip_workers = livestream.render_workers(clip_workers, output_dir)
            shorts = clips_data['shorts']
            failed = []
            if os.environ.get("WATERMARK") == "1":
                # Tells the /videos guard that the clean twins in this
                # directory are not for serving (watermarked.MARKER_FILE).
                import watermarked
                watermarked.mark_job(output_dir)
            stashed = None
            if args.replace_clip:
                import regenerate
                stashed = regenerate.stash(output_dir, args.replace_clip)
            with ThreadPoolExecutor(max_workers=1 if args.replace_clip else min(clip_workers, len(shorts))) as pool:
                # Best clip first: the pool starts work in submission order, so
                # the user's first delivered clip is the strongest one instead
                # of whatever came first in the video.
                # A replacement renders its one clip; the others stay as they are.
                order = [args.replace_clip - 1] if args.replace_clip else clip_render_order(shorts)
                futures = {pool.submit(_process_one_clip, i, shorts[i]): i for i in order}
                for future in as_completed(futures):
                    i = futures[future]
                    try:
                        if not future.result():
                            failed.append(i)
                    except Exception as e:
                        print(f"   ❌ Clip {i+1} failed: {type(e).__name__}: {e}")
                        failed.append(i)

            # A clip that failed mid-render is usually a transient GPU / NVENC
            # condition on a busy card (22-sep-2026: 2 of 3 clips of a job "never
            # rendered" during a CUDA OOM burst). Try each one once more, alone,
            # after a pause and with the cache freed, before giving up on it.
            still_failed = []
            for i in sorted(failed, key=lambda k: clip_render_order(shorts).index(k)):
                print(f"   🔁 Retrying clip {i+1} once…")
                time.sleep(CLIP_RETRY_PAUSE_SECONDS)
                _free_gpu_cache()
                try:
                    if not _process_one_clip(i, shorts[i]):
                        print(f"   ❌ Clip {i+1} failed again.")
                        still_failed.append(i)
                except Exception as e:
                    print(f"   ❌ Clip {i+1} failed again: {type(e).__name__}: {e}")
                    still_failed.append(i)

            # A moment that cannot be rendered twice is replaced by the next
            # one the job found that holds up (regenerate.py): bounded, and
            # never with filler.
            # Not for a light copy: its full-quality windows are the delivered clips' own.
            if (still_failed and clips_data.get("reserve") and not args.replace_clip
                    and light_windows is None and staged_source is None):
                import regenerate
                gemini_key = os.environ.get("GEMINI_API_KEY")
                pool_left = list(clips_data["reserve"])

                def _check_reserve(entry):
                    entry = regenerate.clean(entry, duration)
                    return entry and candidate_review.assess_clip(input_video, entry, transcript, gemini_key,
                                                                  gameplay=True)

                auto_replace_failed(shorts, still_failed[:regenerate.AUTO_REPLACE_MAX], pool_left,
                                    _check_reserve, _process_one_clip)
                clips_data["reserve"] = pool_left

            if stashed is not None:
                number = args.replace_clip
                if number - 1 in still_failed:
                    regenerate.restore_pending(output_dir, number)
                    stashed = None
                    shorts[number - 1] = replaced_clip
                    clips_data["replacement"] = {
                        "clip": number, "status": "failed",
                        "message": f"Clip {number} was kept: its replacement could not be rendered."}
                    print("❌ " + clips_data["replacement"]["message"])
                else:
                    print(f"   The previous clip {number} is kept in the job's .replaced folder.")

            # Persist per-clip render results added by the workers (auto_hook)
            # so the editor can see what is already burned into each clip.
            # Persist layout sidecars and the method even when there is no
            # opening title, caption overlay or Pro suggestion to record.
            if args.replace_clip:
                # Only this clip, the reserve and the outcome: the other clips
                # may have been edited while it rendered, and their record on
                # disk is the current one.
                number = args.replace_clip
                if stashed:
                    clips_data.setdefault("replacement", {})["stash"] = os.path.basename(stashed)
                current = regenerate.merge(regenerate.read_metadata(metadata_file), clips_data, number)
                write_json_atomic(metadata_file, current if current is not None else clips_data, indent=2)
            else:
                write_json_atomic(metadata_file, clips_data, indent=2)
            if stashed:
                regenerate.commit(stashed)  # the metadata names the new clip now

    # Clean up original if requested
    if args.url and not args.keep_original and input_video and os.path.exists(input_video):
        os.remove(input_video)
        print(f"🗑️  Cleaned up downloaded video.")
    if args.url and not args.keep_original and light_windows is not None:
        import light_source
        for name in light_source.window_files(output_dir):
            with contextlib.suppress(OSError):
                os.remove(os.path.join(output_dir, name))
    # The job finished: a later run in this directory must transcribe afresh.
    if not args.skip_analysis:
        clear_transcript_checkpoint(output_dir)

    total_time = time.time() - script_start_time
    print(f"\n⏱️  Total execution time: {total_time:.2f}s")
