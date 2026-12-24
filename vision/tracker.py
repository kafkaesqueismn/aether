"""Camera, hands, and on request faces, objects and motion. Writes packets to stdout, which only the parent process can read.

Packet: u32 length, u8 kind, body (little endian).
  kind 0  status text (utf-8); empty means the camera is running
  kind 1  f64 capture time, f32 inference ms, f32 camera fps, u16 width, u16 height, u8 hands,
          then per hand: u8 is_right, f32 score, 63 f32 image xyz, 63 f32 metric xyz,
          then the picture: one grey byte a pixel, or four (RGBA) when colour is on
  kind 2  f64 capture time, f32 ms, u8 faces, then per face 478 f32 xyz (z towards the back, scaled like x)
  kind 3  f64 capture time, f32 ms, u8 objects, then per object f32 x0 y0 x1 y1 score, u8 length, name
  kind 4  f64 capture time, f32 ms, u8 columns, u8 rows, then per cell f32 xy in pictures per second
stdin takes one byte at a time: which extras to run (1 faces, 2 objects, 4 motion)
whether the picture is in colour (8), and whether the camera mirrors it already (16). Closing it
ends the process. Faces are only outlined: nothing here identifies or remembers a person.
Images are mirrored so the picture behaves like a mirror. Nothing is stored or sent anywhere else.
"""
import argparse, os, struct, sys, threading, time

out = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)  # library chatter must not corrupt the packet stream

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


sending = threading.Lock()


def send(kind, body):
    data = memoryview(struct.pack("<IB", len(body) + 1, kind) + body)
    with sending:
        while data:
            data = data[out.write(data):]


def rgb(bgr):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


class Camera(threading.Thread):
    """Keeps only the newest frame, so slow inference drops frames instead of falling behind."""

    def __init__(self, source):
        super().__init__(daemon=True)
        self.source, self.is_file = source, not source.startswith("/dev/")
        self.ready, self.frame, self.status, self.fps = threading.Condition(), None, "opening camera", 0.0
        self.count = 0

    def publish(self, frame, status):
        with self.ready:
            self.frame = frame and (time.time(), frame[0])
            self.status = status
            self.count += 1
            self.ready.notify_all()

    def after(self, seen):
        """Waits for something newer than `seen`. Returns its number, (time, picture) or None, status."""
        with self.ready:
            if not self.ready.wait_for(lambda: self.count > seen, 2):
                return seen, None, self.status or "camera stalled"
            return self.count, self.frame, self.status

    def run(self):
        while True:
            cap = cv2.VideoCapture(self.source) if self.is_file else cv2.VideoCapture(self.source, cv2.CAP_V4L2)
            if not self.is_file:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            pace = 1 / (cap.get(cv2.CAP_PROP_FPS) or 30) if self.is_file else 0
            last, got = time.time(), False
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                got = True
                now = time.time()
                if pace > now - last:
                    time.sleep(pace - (now - last))
                    now = time.time()
                self.fps += 0.1 * (1 / max(now - last, 1e-3) - self.fps)
                last = now
                if Extra.wanted & 16:
                    frame = cv2.flip(frame, 1)  # undo it, so left and right come out right
                self.publish((frame,), "")
            cap.release()
            if not (self.is_file and got):  # a file simply loops
                self.publish(None, "camera lost, retrying" if got else "camera busy or missing")
                time.sleep(1)


class Extra(threading.Thread):
    """One optional detector at its own pace, so a slow one never holds up the hands."""

    wanted, changed = 0, threading.Condition()

    def __init__(self, camera, bit, kind, load):
        super().__init__(daemon=True)
        self.camera, self.bit, self.kind, self.load = camera, bit, kind, load

    @classmethod
    def listen(cls):
        while byte := os.read(0, 1):
            with cls.changed:
                cls.wanted = byte[0]
                cls.changed.notify_all()
        os._exit(0)  # the parent has gone

    def run(self):
        detect, seen = None, 0
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.wanted & self.bit)
            detect = detect or self.load()
            seen, item, _ = self.camera.after(seen)
            if item is None:
                continue
            begin = time.perf_counter()
            body = detect(*item)
            if body is not None:
                try:
                    send(self.kind, struct.pack("<df", item[0], (time.perf_counter() - begin) * 1000) + body)
                except BrokenPipeError:
                    return


def faces(folder):
    marker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=f"{folder}/face_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO, num_faces=2,
        min_face_detection_confidence=0.7, min_face_presence_confidence=0.7))

    def detect(at, bgr):
        found = marker.detect_for_video(rgb(bgr), int(at * 1000)).face_landmarks
        return struct.pack("<B", len(found)) + b"".join(
            np.array([(1 - q.x, q.y, q.z) for q in f], "<f4").tobytes() for f in found)
    return detect


def objects(folder):
    import onnxruntime as ort
    # the threads made here inherit this: finding things must never slow the hands down
    os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 15)
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")  # waiting threads must sleep
    boxes, clip = (ort.InferenceSession(f"{folder}/{f}.onnx", options, providers=["CPUExecutionProvider"])
                   for f in ("objects", "clip"))
    known = np.load(f"{folder}/names.npz")
    classes, words, rows = known["classes"], known["words"], known["rows"].astype("f4")
    mean, spread = np.array([0.4815, 0.4578, 0.4082], "f4"), np.array([0.2686, 0.2613, 0.2758], "f4")

    def picture(bgr, size):
        rgb = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)[..., ::-1]
        return rgb.astype("f4") / 255

    def brush_or_comb(crop):
        """The detector has no class for these and says remote or spoon. Returns a name and how sure."""
        x = ((picture(crop, 224) - mean) / spread).transpose(2, 0, 1)[None]
        v = clip.run(["image_embeds"], {"pixel_values": x})[0][0]
        p = 100 * rows @ (v / np.linalg.norm(v))
        p = np.exp(p - p.max())
        p = p[:2] / p.sum()
        return str(words[p.argmax()]), float(p.sum())

    def detect(at, bgr):
        h, w = bgr.shape[:2]
        logits, places = boxes.run(None, {"pixel_values": picture(bgr, 448).transpose(2, 0, 1)[None]})
        scores = 1 / (1 + np.exp(-logits[0]))
        found, looked, named = [], [], set()
        for i in np.argsort(-scores.max(1))[:20]:
            name, score = str(classes[scores[i].argmax()]), float(scores[i].max())
            if score < 0.3:
                break
            x, y, a, b = (float(v) for v in places[0][i])
            # several guesses often share a place; two looks a frame is what the CPU has time for
            fresh = all(abs(x - u) + abs(y - v) > 0.05 for u, v in looked)
            if name not in ("person", "cell phone") and a * b < 0.25 and fresh and len(looked) < 2:
                looked.append((x, y))
                r = 0.6 * max(a * w, b * h)
                other, sure = brush_or_comb(bgr[int(max(0, y * h - r)):int(y * h + r) + 1,
                                                int(max(0, x * w - r)):int(x * w + r) + 1])
                if sure > 0.5:
                    if other in named:
                        continue  # the same thing under a second guess
                    named.add(other)
                    name, score = other, sure ** 0.5  # half is already strong among 370 names
            if score >= 0.4 and len(found) < 12:
                found.append(struct.pack("<5fB", 1 - x - a / 2, y - b / 2, 1 - x + a / 2, y + b / 2, score,
                                         len(name.encode())) + name.encode())
        return struct.pack("<B", len(found)) + b"".join(found)
    return detect


def motion_cells(flow, old, new):
    """Average flow per cell of a 32x18 grid, in pixels, and zero where the picture did not change.

    Flow is a guess wherever there is no texture: on a still scene with plain walls, half the cells
    showed movement. So a cell counts only if its pixels changed by clearly more than the noise.
    """
    old, new = (cv2.GaussianBlur(p, (0, 0), 1.5) for p in (old, new))
    # comparing smoother copies averages the grain away and keeps moving shapes
    change = cv2.absdiff(*(cv2.GaussianBlur(p.astype("f4"), (0, 0), 3) for p in (old, new)))
    limit = np.clip(5 * np.median(change), 2, 20)  # over three standard deviations of noise
    real = to_cells((change > limit).astype("f4")) > 0.08
    return to_cells(flow.calc(old, new, None)) * real[..., None]


def to_cells(a):
    return cv2.resize(a, (32, 18), interpolation=cv2.INTER_AREA)


def motion(_):
    flow, before = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST), (0, None)

    def detect(at, bgr):
        nonlocal before
        small = cv2.flip(cv2.cvtColor(cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), 1)
        (last, old), before = before, (at, small)
        if old is None or not 0 < at - last < 0.25:
            return None
        cells = motion_cells(flow, old, small) / np.array([320, 180], "f4") / (at - last)
        return struct.pack("<BB", 32, 18) + cells.astype("<f4").tobytes()
    return detect


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="/dev/video0")
    p.add_argument("--models", required=True, help="folder with the model files")
    a = p.parse_args()
    send(0, b"loading hand model")
    marker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=f"{a.models}/hand_landmarker.task"), running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.7, min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.6))
    cam = Camera(a.source)
    cam.start()
    for bit, kind, load in ((1, 2, faces), (2, 3, objects), (4, 4, motion)):
        Extra(cam, bit, kind, lambda load=load: load(a.models)).start()
    threading.Thread(target=Extra.listen, daemon=True).start()
    stamp = seen = 0
    while True:
        seen, item, status = cam.after(seen)
        if item is None:
            # also how this process notices that the parent has gone: the write fails
            send(0, status.encode())
            continue
        at, bgr = item
        begin = time.perf_counter()
        stamp = max(stamp + 1, int(at * 1000))
        # handedness labels are right for an unmirrored picture, so flip the results, not the input
        r = marker.detect_for_video(rgb(bgr), stamp)
        ms = (time.perf_counter() - begin) * 1000
        look = cv2.COLOR_BGR2RGBA if Extra.wanted & 8 else cv2.COLOR_BGR2GRAY
        picture = cv2.flip(cv2.cvtColor(bgr, look), 1)
        h, w = picture.shape[:2]
        body = [struct.pack("<dffHHB", at, ms, cam.fps, w, h, len(r.hand_landmarks))]
        for side, img, world in zip(r.handedness, r.hand_landmarks, r.hand_world_landmarks):
            body.append(struct.pack("<Bf", side[0].category_name == "Right", side[0].score))
            body.append(np.array([(1 - q.x, q.y, q.z) for q in img], "<f4").tobytes())
            body.append(np.array([(-q.x, q.y, q.z) for q in world], "<f4").tobytes())
        send(1, b"".join(body) + picture.tobytes())


try:
    main()
except (BrokenPipeError, KeyboardInterrupt):
    pass
