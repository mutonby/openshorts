"""Face detection and selfie segmentation over whichever MediaPipe is installed.

The callers (main.py, pro_mode.py, hook_placement.py) were written for the
legacy ``mp.solutions`` API: ``FaceDetection(...).process(rgb).detections``,
each with ``location_data.relative_bounding_box`` (xmin, ymin, width, height
as frame fractions), and ``SelfieSegmentation(...).process(rgb)
.segmentation_mask`` (float32, HxW). The image pins mediapipe 0.10.14 on
Python 3.11, which has that API, and there these factories return the legacy
objects themselves: nothing changes.

No mediapipe built for Python 3.13 (Google Colab's runtime) ships
``mp.solutions`` any more, only the Tasks API. There the same interface is
served by ``mediapipe.tasks``. Full range (``model_selection=1``, what every
caller here asks for) runs the very file the legacy API ran,
``face_detection_full_range_sparse.tflite`` (Google's mediapipe-assets
bucket, the same bytes the 0.10.x wheels carry): Google's newer Tasks
"blaze_face_full_range" model found 3 of the 9 faces the legacy one found on
the same frames, the sparse file through the Tasks API all 9. Short range and
the selfie segmenter use the published Tasks models, which matched the legacy
API on those frames (IoU 0.98, identical person masks).

The files are fetched once into ``MEDIAPIPE_MODEL_DIR`` and checked against
their pinned sha256; ``ensure_models()`` fetches them ahead of time (the Colab
setup calls it, so no job downloads while it runs). A detector loads its model
on its first ``process``, so importing a caller costs nothing.
"""
import hashlib
import os
import tempfile
import threading
import urllib.request

_TASKS = "https://storage.googleapis.com/mediapipe-models/"
_ASSETS = "https://storage.googleapis.com/mediapipe-assets/"

# name -> (URL, sha256). Tasks models at version "1" ("latest" was the same
# bytes when these were pinned).
MODELS = {
    "face_detection_full_range_sparse.tflite": (
        _ASSETS + "face_detection_full_range_sparse.tflite",
        "2c3728e6da56f21e21a320433396fb06d40d9088f2247c05e5635a688d45dfe1"),
    "blaze_face_short_range.tflite": (
        _TASKS + "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"),
    "selfie_segmenter.tflite": (
        _TASKS + "image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite",
        "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b"),
    "selfie_segmenter_landscape.tflite": (
        _TASKS + "image_segmenter/selfie_segmenter_landscape/float16/1/selfie_segmenter_landscape.tflite",
        "490e9ea734313e0de10fa0cd9e3c6133e36ea4db2b7a49bde9ef019f72796b8e"),
}

FACE_MODELS = {0: "blaze_face_short_range.tflite", 1: "face_detection_full_range_sparse.tflite"}
SELFIE_MODELS = {0: "selfie_segmenter.tflite", 1: "selfie_segmenter_landscape.tflite"}

_FETCH_LOCK = threading.Lock()


def model_dir():
    return os.environ.get("MEDIAPIPE_MODEL_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "openshorts", "mediapipe")


def _mediapipe():
    import mediapipe as mp
    return mp


def has_legacy(mp=None):
    """True when this mediapipe still has ``mp.solutions`` (0.10.14 and older).
    Newer builds raise AttributeError on the attribute itself."""
    mp = mp or _mediapipe()
    try:
        solutions = mp.solutions
    except AttributeError:
        return False
    return hasattr(solutions, "face_detection") and hasattr(solutions, "selfie_segmentation")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_path(name, fetch=urllib.request.urlopen):
    """Local path of a pinned model, downloading it first if missing. A file
    whose hash is not the pinned one is never used (a partial or replaced
    download is fetched again; a wrong download raises)."""
    url, digest = MODELS[name]
    folder = model_dir()
    path = os.path.join(folder, name)
    with _FETCH_LOCK:
        if os.path.exists(path) and _sha256(path) == digest:
            return path
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=".part-")
        try:
            with os.fdopen(fd, "wb") as out, fetch(url, timeout=60) as resp:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            got = _sha256(tmp)
            if got != digest:
                raise RuntimeError(f"MediaPipe model {name}: sha256 {got}, expected {digest}")
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return path


def ensure_models(names=None):
    """Fetch the models the Tasks path uses (all by default). Returns their paths."""
    return [model_path(n) for n in (names or MODELS)]


# --- results shaped like the legacy ones -----------------------------------

class _Box:
    __slots__ = ("xmin", "ymin", "width", "height")

    def __init__(self, xmin, ymin, width, height):
        self.xmin, self.ymin, self.width, self.height = xmin, ymin, width, height


class _LocationData:
    __slots__ = ("relative_bounding_box",)

    def __init__(self, box):
        self.relative_bounding_box = box


class _Detection:
    __slots__ = ("location_data", "score")

    def __init__(self, box, score):
        self.location_data = _LocationData(box)
        self.score = [score]


class _FaceResult:
    __slots__ = ("detections",)

    def __init__(self, detections):
        # The legacy result says None, not [], when there is no face.
        self.detections = detections or None


class _SegmentResult:
    __slots__ = ("segmentation_mask",)

    def __init__(self, mask):
        self.segmentation_mask = mask


def _image(mp, rgb):
    import numpy as np
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb, dtype=np.uint8))


class _TasksFaceDetection:
    """``FaceDetection`` on the Tasks API. Boxes come back in pixels; they are
    turned into the frame fractions the legacy API gives."""

    def __init__(self, mp, model_selection, min_detection_confidence):
        self._mp = mp
        self._name = FACE_MODELS[1 if model_selection else 0]
        self._confidence = float(min_detection_confidence)
        self._detector = None

    def _load(self):
        from mediapipe.tasks.python import BaseOptions, vision
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=model_path(self._name)),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=self._confidence)
        self._detector = vision.FaceDetector.create_from_options(options)

    def process(self, rgb):
        if self._detector is None:
            self._load()
        height, width = rgb.shape[:2]
        found = []
        for d in self._detector.detect(_image(self._mp, rgb)).detections:
            b = d.bounding_box
            score = d.categories[0].score if d.categories else 0.0
            found.append(_Detection(_Box(b.origin_x / width, b.origin_y / height,
                                         b.width / width, b.height / height), score))
        return _FaceResult(found)

    def close(self):
        if self._detector is not None:
            self._detector.close()
            self._detector = None


class _TasksSelfieSegmentation:
    """``SelfieSegmentation`` on the Tasks API: the person-confidence mask,
    float32, the input's height and width."""

    def __init__(self, mp, model_selection):
        self._mp = mp
        self._name = SELFIE_MODELS[1 if model_selection else 0]
        self._segmenter = None

    def _load(self):
        from mediapipe.tasks.python import BaseOptions, vision
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=model_path(self._name)),
            running_mode=vision.RunningMode.IMAGE,
            output_confidence_masks=True, output_category_mask=False)
        self._segmenter = vision.ImageSegmenter.create_from_options(options)

    def process(self, rgb):
        import numpy as np
        if self._segmenter is None:
            self._load()
        masks = self._segmenter.segment(_image(self._mp, rgb)).confidence_masks
        # One mask (the person) for these models; with a background mask too,
        # the person is the last one.
        mask = np.array(masks[-1].numpy_view(), dtype=np.float32)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        return _SegmentResult(mask)

    def close(self):
        if self._segmenter is not None:
            self._segmenter.close()
            self._segmenter = None


def face_detection(model_selection=1, min_detection_confidence=0.5):
    """``mp.solutions.face_detection.FaceDetection`` where it exists, else the
    same interface over the Tasks API."""
    mp = _mediapipe()
    if has_legacy(mp):
        return mp.solutions.face_detection.FaceDetection(
            model_selection=model_selection, min_detection_confidence=min_detection_confidence)
    return _TasksFaceDetection(mp, model_selection, min_detection_confidence)


def selfie_segmentation(model_selection=0):
    """``mp.solutions.selfie_segmentation.SelfieSegmentation`` where it exists,
    else the same interface over the Tasks API."""
    mp = _mediapipe()
    if has_legacy(mp):
        return mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=model_selection)
    return _TasksSelfieSegmentation(mp, model_selection)
