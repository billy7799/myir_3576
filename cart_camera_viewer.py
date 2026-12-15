#!/usr/bin/env python3
"""Display three USB cameras and calibrated front stereo depth on the LR3576."""

import argparse
from collections import Counter
import os
from pathlib import Path
import re
import subprocess
from threading import Event, Thread
import time

import cv2
import numpy as np

from floor_step import FloorStepDetector
from dx_stereo_detection import DEFAULT_MODEL, REAR_MAX_AGE, DetectionWorker, StereoPair

TITLE = "LR3576 Cart Camera Viewer"
PANEL = (640, 360)
FRONT_DEPTH_BUTTON = (2 * PANEL[0] - 190, 6, 2 * PANEL[0] - 12, 33)
REAR_AI_BUTTON = (2 * PANEL[0] - 174, PANEL[1] + 6, 2 * PANEL[0] - 12, PANEL[1] + 33)
CALIBRATION = Path(__file__).with_name("lr3576_stereo_rectification.yml")
REFERENCE_CALIBRATION = Path(__file__).with_name("xcg11860_rectification.yml")


def usb_cameras():
    paths = Path("/dev/v4l/by-path").glob("*usb*-video-index0")
    for path in sorted(paths):
        result = subprocess.run(
            ["v4l2-ctl", "-d", str(path), "--list-formats-ext"],
            capture_output=True, text=True, check=False,
        )
        sizes = sorted(set(re.findall(r"Size: Discrete (\d+x\d+)", result.stdout)))
        if sizes:
            yield str(path), sizes


class Camera:
    """Own a V4L2 stream and expose its newest frame to the display loop."""

    def __init__(self, device, size, fps, stop, strict_size=False):
        self.device = device
        self.size = size
        self.fps = fps
        self.stop = stop
        self.strict_size = strict_size
        self.latest = None
        self.status = "Waiting for camera" if device else "Camera not assigned"
        self.thread = Thread(target=self.capture, daemon=True)

    def capture(self):
        if not self.device:
            return
        while not self.stop.is_set():
            if os.path.exists(self.device):
                self.read_stream()
            else:
                self.status = "Camera disconnected"
            self.stop.wait(1)

    def read_stream(self):
        camera = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        try:
            if not camera.isOpened():
                self.status = "Cannot open camera"
                return
            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
            camera.set(cv2.CAP_PROP_FPS, self.fps)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            actual = (int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
                      int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            if self.strict_size and actual != self.size:
                self.status = f"Stereo mode unavailable ({actual[0]}x{actual[1]})"
                return
            while not self.stop.is_set():
                ok, frame = camera.read()
                if not ok:
                    self.status = "Capture failed"
                    break
                if self.strict_size and frame.shape[1::-1] != self.size:
                    self.status = "Unexpected stereo frame size"
                    break
                self.status = "Waiting for fresh frame"
                self.latest = (time.monotonic(), frame)
        finally:
            self.latest = None
            camera.release()

    def frame(self):
        sample = self.latest
        if sample and time.monotonic() - sample[0] < 1.0:
            return sample
        return 0, None


class StereoDepth:
    def __init__(self, calibration):
        fs = cv2.FileStorage(str(calibration), cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            raise ValueError(f"Cannot open calibration file: {calibration}")
        try:
            width = int(fs.getNode("image_width").real())
            height = int(fs.getNode("image_height").real())
            baseline = fs.getNode("baseline_m").real()
            self.swap_eyes = fs.getNode("swap_eyes").real() == 1
            matrices = {key: fs.getNode(key).mat() for key in (
                "K1", "D1", "K2", "D2", "R1", "R2", "P1", "P2"
            )}
        finally:
            fs.release()
        if width <= 0 or height <= 0 or baseline <= 0 or any(
            value is None for value in matrices.values()
        ):
            raise ValueError(f"Incomplete stereo calibration: {calibration}")

        self.eye_size = (width, height)
        self.stereo_size = (2 * width, height)
        self.size = (640, round(height * 640 / width))
        scale = np.diag([self.size[0] / width, self.size[1] / height, 1])
        self.maps = []
        projections = []
        for eye in (1, 2):
            projection = scale @ matrices[f"P{eye}"]
            projections.append(projection)
            self.maps.append(cv2.initUndistortRectifyMap(
                scale @ matrices[f"K{eye}"], matrices[f"D{eye}"],
                matrices[f"R{eye}"], projection, self.size, cv2.CV_16SC2,
            ))
        left, right = projections
        self.focal_baseline = left[0, 0] * baseline
        self.offset = left[0, 2] - right[0, 2]
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=96, blockSize=5,
            P1=8 * 25, P2=32 * 25, uniquenessRatio=10,
            disp12MaxDiff=1, speckleWindowSize=80, speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def process(self, frame):
        return self._process(frame, False)[:3]

    def process_for_detection(self, frame, timestamp):
        rgb, depth_color, coverage, distance = self._process(frame, True)
        return StereoPair(timestamp, rgb, depth_color, coverage, distance)

    def _process(self, frame, rectified_color):
        left, right = np.hsplit(frame, 2)
        if self.swap_eyes:
            left, right = right, left
        gray = []
        rgb = left
        for index, (eye, maps) in enumerate(zip((left, right), self.maps)):
            eye = cv2.resize(eye, self.size, interpolation=cv2.INTER_AREA)
            if rectified_color and index == 0:
                rgb = cv2.remap(eye, *maps, cv2.INTER_LINEAR)
                gray.append(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY))
            else:
                gray.append(cv2.remap(cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY),
                                      *maps, cv2.INTER_LINEAR))
        disparity = self.matcher.compute(*gray).astype(np.float32) / 16
        denominator = disparity - self.offset
        usable = (disparity > 0) & (denominator > 0)
        distance = np.full(disparity.shape, np.inf, np.float32)
        np.divide(self.focal_baseline, denominator, out=distance, where=usable)
        valid = usable & (distance <= 10.0)
        intensity = np.clip((10.0 - distance) * (255 / 9.75), 0, 255).astype(np.uint8)
        colors = cv2.applyColorMap(intensity, cv2.COLORMAP_TURBO)
        colors[~valid] = 0
        distance[~valid] = np.nan
        return rgb, colors, 100 * np.count_nonzero(valid) / valid.size, distance


def tile(title, frame, status, warning=False, *, wide=False):
    width, height = PANEL
    if wide:
        width *= 2
    canvas = np.full((height, width, 3), (25, 24, 23), np.uint8)
    header = 38
    if frame is not None:
        h, w = frame.shape[:2]
        scale = min(width / w, (height - header) / h)
        w, h = round(w * scale), round(h * scale)
        x, y = (width - w) // 2, header + (height - header - h) // 2
        canvas[y:y+h, x:x+w] = cv2.resize(
            frame, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
    if warning:
        canvas[:header] = (22, 38, 153)
    title_x = 14
    if wide:
        title_width = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 1)[0][0]
        title_x = (width - title_width) // 2
    cv2.putText(canvas, title, (title_x, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (245, 245, 245), 1, cv2.LINE_AA)
    if status:
        y = height // 2 if frame is None else height - 12
        status_x = 14
        if wide:
            status_width = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.53, 1)[0][0]
            status_x = max(14, (width - status_width) // 2)
        cv2.putText(canvas, status, (status_x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.53, (185, 205, 239), 1, cv2.LINE_AA)
    border = (15, 70, 255) if warning else (62, 60, 58)
    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), border, 3 if warning else 1)
    return canvas


def front_row(rgb, depth, rgb_status, depth_status, show_depth):
    if not show_depth:
        return tile("Front RGB", rgb, rgb_status, wide=True)
    return np.hstack((tile("Front RGB", rgb, rgb_status),
                      tile("Front Depth", depth, depth_status)))


def draw_toggle(canvas, rect, name, key, enabled, available=True):
    x1, y1, x2, y2 = rect
    label = "ON" if enabled else "OFF"
    fill = (40, 100, 48) if enabled else (65, 62, 60)
    if not available:
        label = "N/A"
        fill = (65, 62, 60)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), fill, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (150, 147, 143), 1)
    cv2.putText(canvas, f"{name} {label} [{key}]", (x1 + 9, y2 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.47, (245, 245, 245), 1, cv2.LINE_AA)


def size_argument(value):
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", value):
        raise argparse.ArgumentTypeError("Use WIDTHxHEIGHT, e.g. 640x480")
    return tuple(map(int, value.split("x")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stereo", help="Verified stereo V4L2 device path")
    parser.add_argument("--floor", help="Floor V4L2 device path")
    parser.add_argument("--rear", help="Rear V4L2 device path")
    parser.add_argument("--floor-size", type=size_argument, default=(640, 480))
    parser.add_argument("--rear-size", type=size_argument, default=(640, 480))
    parser.add_argument("--floor-rotate", type=int, choices=(0, 90, 180, 270), default=0,
                        help="Rotate the floor view clockwise before detection")
    parser.add_argument("--no-floor-step", action="store_true",
                        help="Display the floor video without the step detector")
    default_calibration = CALIBRATION if CALIBRATION.is_file() else REFERENCE_CALIBRATION
    parser.add_argument("--calibration", type=Path, default=default_calibration)
    parser.add_argument("--list", action="store_true", help="List USB capture paths and modes")
    parser.add_argument("--probe", type=float, metavar="SECONDS", help="Measure streams without opening a window")
    parser.add_argument("--duration", type=float, metavar="SECONDS", help="Close the window after this time")
    parser.add_argument("--dx-model", type=Path, default=DEFAULT_MODEL,
                        help="YOLO26n COCO .dxnn with six raw outputs")
    parser.add_argument("--dx-confidence", type=float, default=0.25)
    parser.add_argument("--no-dx", action="store_true", help="Display stereo without NPU detection")
    parser.add_argument("--rear-ai-off", action="store_true",
                        help="Start with rear AI off; press R to toggle")
    parser.add_argument("--front-depth-off", action="store_true",
                        help="Start with depth view hidden; press D to toggle")
    args = parser.parse_args()
    if not 0 < args.dx_confidence < 1:
        parser.error("--dx-confidence must be between zero and one")
    if (args.probe is not None and not args.probe > 0 or
            args.duration is not None and not args.duration > 0):
        parser.error("Duration must be greater than zero")

    if args.list:
        for path, sizes in usb_cameras():
            print(f"{path} -> {os.path.realpath(path)}: {', '.join(sizes)}")
        return 0

    cv2.setNumThreads(2)
    stereo = StereoDepth(args.calibration)
    if args.stereo is None:
        mode = f"{stereo.stereo_size[0]}x{stereo.stereo_size[1]}"
        assigned = {os.path.realpath(path) for path in (args.floor, args.rear) if path}
        candidates = [path for path, sizes in usb_cameras()
                      if mode in sizes and os.path.realpath(path) not in assigned]
        if len(candidates) == 1:
            args.stereo = candidates[0]

    stop = Event()
    cameras = {
        "Front RGB": Camera(args.stereo, stereo.stereo_size, 30, stop, strict_size=True),
        "Floor": Camera(args.floor, args.floor_size, 30, stop),
        "Rear": Camera(args.rear, args.rear_size, 30, stop),
    }
    cameras["Front RGB"].status = "Stereo camera not detected" if not args.stereo else "Waiting for camera"
    paths = [os.path.realpath(camera.device) for camera in cameras.values() if camera.device]
    if len(paths) != len(set(paths)):
        parser.error("Each camera role must use a different capture device")

    gui = args.probe is None
    if gui:
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(TITLE, 1120, 630)
        # GTK3 in OpenCV 4.5 reports visibility as unsupported.
        window_property = cv2.WND_PROP_VISIBLE
        if cv2.getWindowProperty(TITLE, window_property) < 0:
            window_property = cv2.WND_PROP_FULLSCREEN
    for name, camera in cameras.items():
        print(f"{name}: {camera.device or 'unassigned'}", flush=True)
        camera.thread.start()
    start = time.monotonic()
    limit = args.duration if gui else args.probe
    seen = {}
    shapes = {}
    counts = Counter()
    depth_image = rgb = None
    coverage = 0
    floor_view = None
    floor_warning = False
    detector = None if args.no_floor_step else FloorStepDetector(args.floor_rotate)
    rear_enabled = bool(args.rear and not args.no_dx and not args.rear_ai_off)
    worker = None if args.no_dx else DetectionWorker(
        args.dx_model, args.dx_confidence, rear_enabled=rear_enabled
    )
    last_result = None
    last_rear_result = None
    show_front_depth = not args.front_depth_off

    def toggle_depth():
        nonlocal show_front_depth
        show_front_depth = not show_front_depth
        mode = "ON" if show_front_depth else "OFF"
        print(f"Front Depth {mode} | depth={counts['Front Depth']}, "
              f"ranges={counts['DX distances']}", flush=True)

    def toggle_rear():
        if worker is None or not args.rear or worker.error is not None:
            return
        worker.set_rear_enabled(not worker.rear_enabled)
        mode = "ON" if worker.rear_enabled else "OFF"
        print(f"Rear AI {mode} | front={worker.completed}, rear={worker.rear_completed}",
              flush=True)

    def mouse_event(event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONUP:
            return
        for (x1, y1, x2, y2), toggle in ((FRONT_DEPTH_BUTTON, toggle_depth),
                                          (REAR_AI_BUTTON, toggle_rear)):
            if x1 <= x <= x2 and y1 <= y <= y2:
                toggle()
                break

    if gui:
        cv2.setMouseCallback(TITLE, mouse_event)
    if worker is not None and args.rear:
        print(f"Rear AI {'ON' if rear_enabled else 'OFF'}", flush=True)
    examples = {}
    try:
        while limit is None or time.monotonic() - start < limit:
            samples = {name: camera.frame() for name, camera in cameras.items()}
            for name, (timestamp, frame) in samples.items():
                if frame is not None and timestamp != seen.get(name):
                    seen[name] = timestamp
                    shapes[name] = frame.shape[1::-1]
                    counts[name] += 1
                    if name == "Front RGB":
                        if worker is not None and worker.error is None:
                            pair = stereo.process_for_detection(frame, timestamp)
                            rgb, depth_image, coverage = pair.rgb, pair.depth_color, pair.coverage
                            worker.submit(pair)
                        else:
                            rgb, depth_image, coverage = stereo.process(frame)
                        counts["Front Depth"] += 1
                    if name == "Rear" and worker is not None and worker.error is None:
                        worker.submit_rear(timestamp, frame)
                    if name == "Floor" and detector is not None:
                        floor_view, warning = detector.update(frame, timestamp)
                        if warning != floor_warning:
                            print("Floor: possible step" if warning else "Floor: step alert cleared",
                                  flush=True)
                        floor_warning = warning
            if samples["Front RGB"][1] is None:
                depth_image = rgb = None
            if samples["Floor"][1] is None and detector is not None and floor_view is not None:
                detector.reset()
                floor_view = None
                floor_warning = False
            result = worker.result if worker else None
            if result is not None and result is not last_result:
                last_result = result
                for name, score, distance in result.objects:
                    if name not in examples or distance is not None:
                        examples[name] = distance
                    counts["DX detections"] += 1
                    counts["DX distances"] += distance is not None
                if result.objects and counts["DX detections"] == len(result.objects):
                    print(f"DX-M1M live detections: {result.objects}", flush=True)
            rear_result = worker.rear_result if worker else None
            if rear_result is not None and rear_result is not last_rear_result:
                last_rear_result = rear_result
                for name, zone in rear_result.objects:
                    counts[f"Rear {name}"] += 1
                if rear_result.objects and not counts["Rear logged"]:
                    counts["Rear logged"] = 1
                    print(f"Rear AI live targets: {rear_result.objects}", flush=True)
            if not gui:
                time.sleep(0.005)
                continue

            front_status = cameras["Front RGB"].status if rgb is None else ""
            rgb_view, depth_view, view_coverage = rgb, depth_image, coverage
            if worker is not None and rgb is not None:
                if worker.error:
                    front_status = "DX-M1M unavailable (see log)"
                elif result is not None and time.monotonic() - result.pair.timestamp < 0.8:
                    rgb_view, depth_view = result.overlay, result.pair.depth_color
                    view_coverage = result.pair.coverage
                    front_status = f"DX-M1M | {len(result.objects)} objects"
                else:
                    front_status = "Waiting for DX-M1M"
            depth_status = (f"{view_coverage:.1f}% valid | near: red, far: blue"
                            if depth_view is not None else "Waiting for stereo pair")
            floor = floor_view if detector is not None else samples["Floor"][1]
            floor_title = "Floor - CAUTION: POSSIBLE STEP" if floor_warning else "Floor"
            rear = samples["Rear"][1]
            rear_status = cameras["Rear"].status if rear is None else ""
            rear_available = bool(worker is not None and args.rear and worker.error is None)
            rear_active = rear_available and worker.rear_enabled
            if rear is not None and rear_active:
                if rear_result and time.monotonic() - rear_result.timestamp < REAR_MAX_AGE:
                    rear = rear_result.overlay
                    rear_status = f"YOLO26n | {len(rear_result.objects)} targets"
                else:
                    rear_status = "Waiting for rear detection"
            top = front_row(rgb_view, depth_view, front_status, depth_status, show_front_depth)
            floor_status = cameras["Floor"].status if floor is None else ""
            bottom = np.hstack((tile(floor_title, floor, floor_status, warning=floor_warning),
                                tile("Rear", rear, rear_status)))
            canvas = np.vstack((top, bottom))
            draw_toggle(canvas, FRONT_DEPTH_BUTTON, "Front Depth", "D", show_front_depth)
            draw_toggle(canvas, REAR_AI_BUTTON, "Rear AI", "R", rear_active, rear_available)
            cv2.imshow(TITLE, canvas)
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("d"), ord("D")):
                toggle_depth()
            if key in (ord("r"), ord("R")):
                toggle_rear()
            if key in (ord("q"), 27):
                break
            try:
                window_state = cv2.getWindowProperty(TITLE, window_property)
            except cv2.error:
                break
            if window_state < 0 or (window_property == cv2.WND_PROP_VISIBLE and window_state == 0):
                break
    finally:
        stop.set()
        if worker is not None:
            worker.close()
        for camera in cameras.values():
            camera.thread.join(timeout=0.4)
        if gui:
            cv2.destroyAllWindows()

    if not gui:
        for name, camera in cameras.items():
            if counts[name]:
                w, h = shapes[name]
                print(f"{name}: {counts[name]} frames at {w}x{h}")
            else:
                print(f"{name}: 0 frames ({camera.status})")
        print(f"Front Depth: {counts['Front Depth']} maps, last valid pixels {coverage:.1f}%")
        if worker is not None:
            print(f"DX-M1M: {worker.completed} completed pairs, {counts['DX detections']} detections, "
                  f"{counts['DX distances']} distances")
            for name, distance in sorted(examples.items()):
                value = "n/a" if distance is None else f"{distance:.2f} m"
                print(f"  {name}: {value}")
            if args.rear:
                targets = sorted((key[5:], count) for key, count in counts.items()
                                 if key.startswith("Rear ") and key != "Rear logged")
                print(f"Rear DX-M1M: {worker.rear_completed} completed frames, {targets}")
                if rear_enabled and not worker.rear_completed:
                    return 1
            if args.stereo and not worker.completed:
                return 1
        if any(camera.device and not counts[name] for name, camera in cameras.items()):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
