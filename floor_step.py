"""Flag persistent crosswise edges in the floor camera's travel corridor."""

import math

import cv2
import numpy as np


ANALYSIS_SIZE = (320, 240)
ROI = (51, 90, 269, 221)
ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def step_edge(frame):
    """Find a long edge separating two distinct floor regions."""
    x0, y0, x1, y1 = ROI
    small = cv2.resize(frame, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 38, 92)
    segments = cv2.HoughLinesP(edges, 1, np.pi / 180, 35,
                               minLineLength=92, maxLineGap=13)
    if segments is None:
        return None

    best = None
    best_score = 0.0
    for xa, ya, xb, yb in segments[:, 0]:
        dx, dy = int(xb - xa), int(yb - ya)
        if abs(dx) < 92 or abs(dy) > 0.40 * abs(dx):
            continue
        if min(ya, yb) < 20 or max(ya, yb) >= gray.shape[0] - 20:
            continue
        if not min(xa, xb) < gray.shape[1] // 2 < max(xa, xb):
            continue

        fraction = np.linspace(0.12, 0.88, 13)
        xs = np.rint(xa + dx * fraction).astype(int)
        ys = np.rint(ya + dy * fraction).astype(int)
        # Compare broad bands on either side so thin markings have less influence.
        above = blurred[ys + np.arange(-20, -5)[:, None], xs].mean(axis=0)
        below = blurred[ys + np.arange(6, 21)[:, None], xs].mean(axis=0)
        difference = below - above
        contrast = float(np.median(difference))
        if abs(contrast) < 16 or np.count_nonzero(difference * np.sign(contrast) >= 12) < 10:
            continue
        score = abs(dx) * min(abs(contrast), 45.0)
        if score > best_score:
            best_score = score
            best = (int(xa + x0), int(ya + y0), int(xb + x0), int(yb + y0))
    return best


class FloorStepDetector:
    def __init__(self, rotation=0):
        self.rotation = ROTATIONS.get(rotation)
        self.reset()

    def reset(self):
        self.line = None
        self.first_seen = 0.0
        self.last_seen = 0.0
        self.matches = 0
        self.warning = False

    def update(self, frame, timestamp):
        if self.rotation is not None:
            frame = cv2.rotate(frame, self.rotation)
        line = step_edge(frame)
        if line is not None:
            if self.line is None or not self._continues(line, timestamp):
                self.reset()
                self.first_seen = timestamp
            self.line = line
            self.last_seen = timestamp
            self.matches += 1
            self.warning = self.matches >= 3 and timestamp - self.first_seen >= 0.25
        elif timestamp - self.last_seen >= 0.45:
            self.reset()

        frame = frame.copy()
        h, w = frame.shape[:2]
        sx, sy = w / ANALYSIS_SIZE[0], h / ANALYSIS_SIZE[1]
        x0, y0, x1, y1 = ROI
        color = (15, 70, 255) if self.warning else (115, 206, 195)
        cv2.rectangle(frame, (round(x0 * sx), round(y0 * sy)),
                      (round(x1 * sx), round(y1 * sy)), color, 2, cv2.LINE_AA)
        if self.warning:
            x0, y0, x1, y1 = self.line
            cv2.line(frame, (round(x0 * sx), round(y0 * sy)),
                     (round(x1 * sx), round(y1 * sy)), color, 4, cv2.LINE_AA)
        return frame, self.warning

    def _continues(self, line, timestamp):
        a, b = self.line, line
        prev_y = (a[1] + a[3]) / 2
        next_y = (b[1] + b[3]) / 2
        return timestamp - self.last_seen < 0.45 and math.fabs(next_y - prev_y) < 30
