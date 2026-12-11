"""Read-only camera bridge, verified ONNX pipeline and bounded live state."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import cv2
import numpy as np
import onnxruntime as ort

from ocr import Recognizer
from course_demo.project_ocr import eligible_ocr_vote

OCR_SHA256 = '4bd7e6c3424be3ee749023f65ddf76a80e8aabfdb4f1531290fb88c98f8f34c1'
DETECTOR_SHA256 = 'e5350bb2152eb44fa129b2438d1e39bbbf3c27accfe51cd893ce6e17d028d0b9'
CAMERAS = ('A_CAMERA_01', 'A_CAMERA_02')
MAX_JPEG = 2 * 1024 * 1024
MAX_AGE = 5.0


class DemoError(Exception):
    """Only fixed, non-sensitive error codes may reach the UI or console."""


def verify_file(path, expected):
    if not Path(path).is_file():
        raise DemoError('MODEL_FILE_MISSING')
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise DemoError('MODEL_HASH_MISMATCH')


def timestamp_epoch(value):
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if parsed.tzinfo is None:
            raise ValueError()
        return parsed.timestamp()
    except (ValueError, TypeError, AttributeError, OverflowError):
        raise DemoError('FRAME_TIMESTAMP_INVALID') from None


def fresh_epoch(value, now=None):
    epoch = timestamp_epoch(value)
    age = (time.time() if now is None else now) - epoch
    if not -1 <= age <= MAX_AGE:
        raise DemoError('FRAME_STALE')
    return epoch


@dataclass(frozen=True)
class FramePacket:
    jpeg: bytes
    received_at: str
    source_kind: str = 'RTSP_FRAME_BRIDGE'


class NoRedirect(HTTPRedirectHandler):
    # Не передаём токен моста по неожиданному Location другого сервера.
    def redirect_request(self, *args, **kwargs):
        return None


class FrameBridge:
    """Reads only the installed loopback bridge, never RTSP or camera credentials."""
    def __init__(self, project, port=8091):
        self.token_file = Path(project) / 'data/cv/live_token.json'
        if type(port) is not int or not 1 <= port <= 65535:
            raise DemoError('BRIDGE_PORT_INVALID')
        self.port = port

    def read(self, camera):
        if camera not in CAMERAS:
            raise DemoError('CAMERA_ID_INVALID')
        try:
            if self.token_file.stat().st_size > 8192:
                raise ValueError()
            token = json.loads(self.token_file.read_text())['token']
            if not isinstance(token, str) or not 16 <= len(token) <= 256:
                raise ValueError()
        except (OSError, ValueError, KeyError, TypeError):
            raise DemoError('BRIDGE_TOKEN_UNAVAILABLE') from None
        request = Request(f'http://127.0.0.1:{self.port}/frame/{camera}',
                          headers={'X-CV-Token': token})
        try:
            # Each call reloads the token, so a CV restart does not need a demo restart.
            opener = build_opener(ProxyHandler({}), NoRedirect())
            with opener.open(request, timeout=2) as response:
                stamp = response.headers.get('X-Frame-Received-At', '')
                fresh_epoch(stamp)
                if response.headers.get_content_type() != 'image/jpeg':
                    raise DemoError('FRAME_CONTENT_INVALID')
                jpeg = response.read(MAX_JPEG + 1)
                if not 1 <= len(jpeg) <= MAX_JPEG:
                    raise DemoError('FRAME_SIZE_INVALID')
                return FramePacket(jpeg, stamp)
        except HTTPError as exc:
            code = 'BRIDGE_AUTH_FAILED' if exc.code in (401, 403) else 'BRIDGE_FRAME_UNAVAILABLE'
            raise DemoError(code) from None
        except (OSError, ValueError):
            raise DemoError('BRIDGE_UNAVAILABLE') from None


class InstalledGateBridge:
    """Optional adapter to the installation's read-only GateFrames.snapshot API."""
    def __init__(self, project, frames=None):
        if frames is not None:
            self.frames = frames
            return
        root = Path(project).resolve()
        if not (root/'config/cv_anpr.local.json').is_file():
            raise DemoError('CAMERA_LOCAL_CONFIG_REQUIRED')
        try:
            # Read credentials only inside the existing installed implementation.
            # No camera addresses or credentials are copied to the demo UI.
            sys.path.insert(0, str(root))
            from dotenv import load_dotenv
            load_dotenv(root/'.env', override=False)
            from aiparklog.cameras.gates import GateFrames
            self.frames = GateFrames()
        except Exception:
            raise DemoError('INSTALLED_GATE_ADAPTER_UNAVAILABLE') from None

    def read(self, camera):
        if camera not in CAMERAS:
            raise DemoError('CAMERA_ID_INVALID')
        try:
            jpeg, stamp, kind = self.frames.snapshot(camera)
            if kind not in ('RTSP_FRAME', 'NVR_SNAPSHOT'):
                raise DemoError('SNAPSHOT_SOURCE_INVALID')
            if not isinstance(jpeg, bytes) or not 1 <= len(jpeg) <= MAX_JPEG:
                raise DemoError('FRAME_SIZE_INVALID')
            fresh_epoch(stamp)
            return FramePacket(jpeg, stamp, kind)
        except DemoError:
            raise
        except Exception:
            # Native errors may include endpoints, so never expose their text.
            raise DemoError('INSTALLED_SNAPSHOT_UNAVAILABLE') from None


def read_rois(project):
    path = Path(project) / 'config/cv_anpr.local.json'
    if not path.exists():
        return {key: [0, 0, 1, 1] for key in CAMERAS}, 'full_frame'
    try:
        if path.stat().st_size > 65536:
            raise ValueError()
        rows = json.loads(path.read_text())['cameras']
        result = {}
        for row in rows:
            key, box = row['id'], row['roi']
            if key not in CAMERAS or key in result or len(box) != 4:
                raise ValueError()
            if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in box):
                raise ValueError()
            if box[2] - box[0] < .1 or box[3] - box[1] < .1:
                raise ValueError()
            result[key] = box
        if set(result) != set(CAMERAS):
            raise ValueError()
        return result, 'configured_camera_roi'
    except (OSError, ValueError, KeyError, TypeError):
        raise DemoError('CAMERA_ROI_CONFIG_INVALID') from None


def suppress(boxes, threshold=.45):
    selected = []
    for box in sorted(boxes, key=lambda b: b['confidence'], reverse=True)[:200]:
        a = box['box']
        overlap = False
        for previous in selected:
            b = previous['box']
            inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            union = (a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - inter
            if union > 0 and inter / union > threshold:
                overlap = True
                break
        if not overlap:
            selected.append(box)
        if len(selected) == 16:
            break
    return selected


def decode_detector(output, ratio, padding, width, height, threshold=.4):
    """The pinned plate YOLOX export already decodes grid coordinates."""
    if output.shape != (1, 8400, 6) or not np.isfinite(output).all():
        raise DemoError('DETECTOR_OUTPUT_INVALID')
    rows = output[0]
    scores = rows[:, 4] * rows[:, 5]
    boxes = []
    for index in np.flatnonzero((scores >= threshold) & (scores <= 1.001)):
        cx, cy, w, h = rows[index, :4]
        if w <= 0 or h <= 0:
            continue
        box = [(cx-w/2-padding[0])/ratio/width, (cy-h/2-padding[1])/ratio/height,
               (cx+w/2-padding[0])/ratio/width, (cy+h/2-padding[1])/ratio/height]
        box = [float(np.clip(v, 0, 1)) for v in box]
        if box[2] > box[0] and box[3] > box[1]:
            boxes.append({'box': box, 'confidence': float(scores[index])})
    return suppress(boxes)


def jpeg_b64(image, max_width=1100):
    if image.shape[1] > max_width:
        image = cv2.resize(image, (max_width, max(1, round(image.shape[0]*max_width/image.shape[1]))))
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise DemoError('PREVIEW_ENCODE_FAILED')
    return base64.b64encode(data).decode('ascii')


class LivePipeline:
    def __init__(self, detector_path, ocr_path):
        verify_file(detector_path, DETECTOR_SHA256)
        verify_file(ocr_path, OCR_SHA256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.detector = ort.InferenceSession(str(detector_path), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        source = self.detector.get_inputs()[0]
        shape = source.shape
        if (len(shape) != 4 or shape[1] != 3 or source.type != 'tensor(float)'
                or any(isinstance(value, int) and value != expected
                       for value, expected in zip(shape, (1, 3, 640, 640)))):
            raise DemoError('DETECTOR_INPUT_INVALID')
        self.detector_input = source.name
        self.ocr = Recognizer(Path(ocr_path))
        self.lock = threading.Lock()

    def detect(self, image):
        height, width = image.shape[:2]
        ratio = min(640/width, 640/height)
        w, h = max(1, round(width*ratio)), max(1, round(height*ratio))
        dx, dy = (640-w)//2, (640-h)//2
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[dy:dy+h, dx:dx+w] = cv2.resize(image, (w, h))[:, :, ::-1]
        # Existing detector expects float32 RGB 0..255, not normalized 0..1.
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
        output = self.detector.run(None, {self.detector_input: tensor})[0]
        return decode_detector(output, ratio, (dx, dy), width, height)

    def analyze(self, jpeg, roi):
        started = time.perf_counter()
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or min(frame.shape[:2]) < 16 or frame.shape[0]*frame.shape[1] > 16_000_000:
            raise DemoError('FRAME_DECODE_INVALID')
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = roi
        left, top, right, bottom = int(x1*width), int(y1*height), int(x2*width), int(y2*height)
        region = frame[top:bottom, left:right]
        if min(region.shape[:2]) < 16:
            raise DemoError('FRAME_ROI_TOO_SMALL')
        rh, rw = region.shape[:2]
        predictions = []
        with self.lock:
            for detection in self.detect(region):
                a, b, c, d = detection['box']
                if (c-a)*rw < 16 or (d-b)*rh < 8:
                    continue
                dx, dy = (c-a)*.03, (d-b)*.12
                crop = region[max(0, int((b-dy)*rh)):min(rh, int((d+dy)*rh)),
                              max(0, int((a-dx)*rw)):min(rw, int((c+dx)*rw))]
                if min(crop.shape[:2]) < 8:
                    continue
                result = self.ocr.predict(crop)
                vote = {'raw': result['text'], 'confidence': result['confidence'],
                        'min_char_confidence': result['minimum_character_confidence']}
                box = [(left+a*rw)/width, (top+b*rh)/height,
                       (left+c*rw)/width, (top+d*rh)/height]
                predictions.append({**result, 'accepted': bool(eligible_ocr_vote(vote, .85)),
                                    'box': box, 'detector_confidence': detection['confidence'],
                                    'crop_jpeg': jpeg_b64(crop, 320)})
                if len(predictions) == 4:
                    break
        # The browser draws boxes, so their labels do not obscure OCR input pixels.
        return {'preview_jpeg': jpeg_b64(frame), 'detections': predictions,
                'inference_ms': round((time.perf_counter()-started)*1000, 2),
                'frame_width': width, 'frame_height': height}


class LiveSession:
    def __init__(self, bridge, pipeline, rois, interval=.8):
        self.bridge, self.pipeline, self.rois = bridge, pipeline, rois
        self.interval = interval
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.states = {key: {'id': key, 'status': 'CONNECTING', 'processed_frames': 0,
                             'sequence': 0, 'received_at': None, 'detections': []} for key in CAMERAS}
        self.threads = []

    def start(self):
        for key in CAMERAS:
            thread = threading.Thread(target=self.work, args=(key,), daemon=True)
            self.threads.append(thread)
            thread.start()

    def fail(self, camera, code):
        # Clear the last image and predictions on source/inference failure.
        with self.lock:
            state = self.states[camera]
            self.states[camera] = {key: state[key] for key in
                                  ('id', 'processed_frames', 'sequence', 'received_at')}
            self.states[camera].update(status=code, detections=[])

    def step(self, camera):
        try:
            packet = self.bridge.read(camera)
            fresh_epoch(packet.received_at)
            with self.lock:
                last_stamp = self.states[camera]['received_at']
            if packet.received_at == last_stamp:
                # Polling the same bridge packet is not a new processed frame.
                return
            if last_stamp and timestamp_epoch(packet.received_at) < timestamp_epoch(last_stamp):
                raise DemoError('FRAME_OUT_OF_ORDER')
            result = self.pipeline.analyze(packet.jpeg, self.rois[camera])
            # A frame can expire while waiting for the shared inference lock.
            fresh_epoch(packet.received_at)
            with self.lock:
                old = self.states[camera]
                self.states[camera] = {'id': camera, 'status': 'RUNNING',
                                      'processed_frames': old['processed_frames']+1,
                                      'sequence': old['sequence']+1,
                                      'received_at': packet.received_at,
                                      'source_kind': packet.source_kind, **result}
        except DemoError as exc:
            self.fail(camera, str(exc))
        except Exception:
            self.fail(camera, 'INFERENCE_FAILED')

    def work(self, camera):
        while not self.stop.is_set():
            self.step(camera)
            self.stop.wait(self.interval)

    def snapshot(self, include_images=True):
        with self.lock:
            rows = [dict(self.states[key]) for key in CAMERAS]
        for row in rows:
            epoch = timestamp_epoch(row['received_at']) if row['received_at'] else None
            age = time.time()-epoch if epoch is not None else None
            row['age_seconds'] = round(age, 2) if age is not None else None
            if row['status'] == 'RUNNING' and (age is None or not -1 <= age <= MAX_AGE):
                row.update(status='FRAME_STALE', detections=[])
                row.pop('preview_jpeg', None)
            if not include_images:
                row.pop('preview_jpeg', None)
                row.pop('detections', None)
        return rows

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=4)
