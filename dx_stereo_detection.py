"""YOLO26n on DX-M1M, using a matching rectified stereo depth frame."""

from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Thread
import time

import cv2
import numpy as np


BUNDLED_MODEL = Path(__file__).resolve().parent / "models/yolo26n.dxnn"
DEFAULT_MODEL = BUNDLED_MODEL if BUNDLED_MODEL.is_file() else (Path.home() / "nfs/dx-all-suite/dx-agent-dev-showcase"
                 / "ultralytics-retrain-eval-deepx-export-ppe/yolo26n_deepx_model/yolo26n.dxnn")
COCO = (
    "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|"
    "fire hydrant|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|"
    "elephant|bear|zebra|giraffe|backpack|umbrella|handbag|tie|suitcase|frisbee|"
    "skis|snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|surfboard|"
    "tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|banana|apple|"
    "sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|"
    "potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|"
    "microwave|oven|toaster|sink|refrigerator|book|clock|vase|scissors|"
    "teddy bear|hair drier|toothbrush"
).split("|")


@dataclass(frozen=True)
class StereoPair:
    timestamp: float
    rgb: np.ndarray
    depth_color: np.ndarray
    coverage: float
    distance: np.ndarray


@dataclass(frozen=True)
class DetectionResult:
    pair: StereoPair
    overlay: np.ndarray
    objects: tuple


def box_distance(depth, box):
    """Estimate axial distance from the central area of a detected object."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    roi = depth[y1 + h // 4:y2 - h // 4, x1 + w // 4:x2 - w // 4]
    valid = roi[np.isfinite(roi)]
    if valid.size < max(12, 0.25 * roi.size):
        return None
    return float(np.median(valid))


class Yolo26:
    def __init__(self, path, confidence):
        from dx_engine import InferenceEngine, InferenceOption

        if not path.is_file():
            raise FileNotFoundError(path)
        option = InferenceOption()
        option.use_ort = False
        self.engine = InferenceEngine(str(path), option)
        inputs = self.engine.get_input_tensors_info()
        if (len(inputs) != 1 or tuple(inputs[0]["shape"]) != (1, 640, 640, 3)
                or np.dtype(inputs[0]["dtype"]) != np.uint8):
            raise ValueError("YOLO26n requires one NHWC uint8 640x640 input")
        self.confidence = confidence
        self.min_logit = np.log(confidence / (1 - confidence))

    def predict(self, bgr):
        height, width = bgr.shape[:2]
        scale = min(640 / width, 640 / height)
        new_w, new_h = round(width * scale), round(height * scale)
        dx, dy = (640 - new_w) // 2, (640 - new_h) // 2
        image = np.full((1, 640, 640, 3), 114, np.uint8)
        image[0, dy:dy + new_h, dx:dx + new_w] = cv2.cvtColor(
            cv2.resize(bgr, (new_w, new_h)), cv2.COLOR_BGR2RGB
        )
        outputs = self.engine.run(image)
        heads = {tuple(np.asarray(output).shape): np.asarray(output) for output in outputs}
        expected = {(1, channels, size, size) for channels in (4, 80) for size in (80, 40, 20)}
        if len(outputs) != 6 or heads.keys() != expected:
            raise ValueError("Unexpected YOLO26n output tensors")
        boxes, scores, classes = [], [], []
        for size in (80, 40, 20):
            logits = heads[1, 80, size, size][0]
            maximum = np.max(logits, axis=0)
            ys, xs = np.nonzero(np.isfinite(maximum) & (maximum >= self.min_logit))
            offsets = heads[1, 4, size, size][0][:, ys, xs]
            stride = 640 // size
            for i, (y, x) in enumerate(zip(ys, xs)):
                l, t, r, b = offsets[:, i]
                if not np.isfinite((l, t, r, b)).all():
                    continue
                cx, cy = x + 0.5, y + 0.5
                x1 = round(np.clip(((cx - l) * stride - dx) / scale, 0, width - 1))
                y1 = round(np.clip(((cy - t) * stride - dy) / scale, 0, height - 1))
                x2 = round(np.clip(((cx + r) * stride - dx) / scale, 0, width - 1))
                y2 = round(np.clip(((cy + b) * stride - dy) / scale, 0, height - 1))
                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue
                boxes.append((x1, y1, x2, y2))
                scores.append(float(1 / (1 + np.exp(-maximum[y, x]))))
                classes.append(int(np.argmax(logits[:, y, x])))
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:30]
        return [(COCO[classes[i]], scores[i], boxes[i]) for i in order]


def annotate(pair, detections):
    annotated = pair.rgb.copy()
    objects = []
    for name, score, box in detections:
        distance = box_distance(pair.distance, box)
        x1, y1, x2, y2 = box
        label = f"{name} {score:.0%}  " + (f"{distance:.2f} m" if distance is not None else "n/a")
        color = (22, 199, 255) if name == "person" else (245, 220, 70)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        width, height = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0]
        x = min(x1, max(0, annotated.shape[1] - width - 8))
        y = y1 - height - 8 if y1 >= height + 8 else y1
        cv2.rectangle(annotated, (x, y), (x + width + 8, y + height + 8), color, -1)
        cv2.putText(annotated, label, (x + 4, y + height + 3), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (25, 25, 25), 1, cv2.LINE_AA)
        objects.append((name, score, distance))
    return DetectionResult(pair, annotated, tuple(objects))


REAR_CLASSES = frozenset(("person", "bicycle", "motorcycle", "car", "bus", "truck"))
REAR_INTERVAL = 1 / 3
REAR_MAX_AGE = 0.8


@dataclass(frozen=True)
class RearResult:
    timestamp: float
    overlay: np.ndarray
    objects: tuple


def annotate_rear(timestamp, frame, detections):
    overlay = frame.copy()
    width = frame.shape[1]
    objects = []
    for name, score, (x1, y1, x2, y2) in detections:
        if name not in REAR_CLASSES:
            continue
        center = (x1 + x2) / (2 * width)
        zone = "left" if center < 1 / 3 else "right" if center > 2 / 3 else "center"
        color = (80, 230, 255)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {score:.0%}  {zone}"
        label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0]
        x = min(x1, max(0, width - label_width - 8))
        y = max(16, y1 - 4)
        cv2.rectangle(overlay, (x, y - 15), (x + label_width + 8, y + 4), color, -1)
        cv2.putText(overlay, label, (x + 4, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (25, 25, 25), 1, cv2.LINE_AA)
        objects.append((name, zone))
    return RearResult(timestamp, overlay, tuple(objects))


class DetectionWorker:
    """Share a single NPU engine, giving the newest front pair priority."""

    def __init__(self, path, confidence, rear_enabled=False):
        self.result = None
        self.completed = 0
        self.rear_result = None
        self.rear_completed = 0
        self.error = None
        self.pending = None
        self.rear_pending = None
        self.rear_enabled = rear_enabled
        self.rear_generation = 0
        self.stopped = False
        self.condition = Condition()
        self.thread = Thread(target=self._run, args=(path, confidence), daemon=True)
        self.thread.start()

    def submit(self, pair):
        with self.condition:
            self.pending = pair
            self.condition.notify()

    def submit_rear(self, timestamp, frame):
        with self.condition:
            if self.rear_enabled:
                self.rear_pending = timestamp, frame
                self.condition.notify()

    def set_rear_enabled(self, enabled):
        with self.condition:
            if enabled != self.rear_enabled:
                self.rear_enabled = enabled
                self.rear_generation += 1
                self.rear_pending = self.rear_result = None
                self.condition.notify()

    def _run(self, path, confidence):
        try:
            detector = Yolo26(path, confidence)
            next_rear = 0.0
            while True:
                with self.condition:
                    while not self.stopped and self.pending is None:
                        if self.rear_pending is None:
                            self.condition.wait()
                        else:
                            delay = next_rear - time.monotonic()
                            if delay <= 0:
                                break
                            self.condition.wait(timeout=delay)
                    if self.stopped:
                        return
                    pair, self.pending = self.pending, None
                    if pair is None:
                        (timestamp, frame), self.rear_pending = self.rear_pending, None
                        generation = self.rear_generation
                if pair is not None:
                    self.result = annotate(pair, detector.predict(pair.rgb))
                    self.completed += 1
                    continue
                now = time.monotonic()
                if now - timestamp >= REAR_MAX_AGE:
                    continue
                next_rear = now + REAR_INTERVAL
                result = annotate_rear(timestamp, frame, detector.predict(frame))
                with self.condition:
                    if generation == self.rear_generation:
                        self.rear_result = result
                        self.rear_completed += 1
        except Exception as exc:
            self.error = str(exc)
            print(f"DX-M1M unavailable: {exc}", flush=True)

    def close(self):
        with self.condition:
            self.stopped = True
            self.condition.notify()
        self.thread.join(timeout=1.0)
