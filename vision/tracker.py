"""Camera and hand landmarks. Writes packets to stdout, which only the parent process can read.

Packet: u32 length, u8 kind, body (little endian).
  kind 0  status text (utf-8); empty means the camera is running
  kind 1  f64 capture time, f32 inference ms, f32 camera fps, u16 width, u16 height, u8 hands,
          then per hand: u8 is_right, f32 score, 63 f32 image xyz, 63 f32 metric xyz,
          then width * height grey pixels
Images are mirrored so the picture behaves like a mirror. Nothing is stored or sent anywhere else.
"""
import argparse, os, struct, sys, threading, time

out = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)  # library chatter must not corrupt the packet stream

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


def send(kind, body):
    data = memoryview(struct.pack("<IB", len(body) + 1, kind) + body)
    while data:
        data = data[out.write(data):]


class Camera(threading.Thread):
    """Keeps only the newest frame, so slow inference drops frames instead of falling behind."""

    def __init__(self, source):
        super().__init__(daemon=True)
        self.source, self.is_file = source, not source.startswith("/dev/")
        self.ready, self.frame, self.status, self.fps = threading.Condition(), None, "opening camera", 0.0

    def publish(self, frame, status):
        with self.ready:
            self.frame = frame and (time.time(), frame[0])
            self.status = status
            self.ready.notify()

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
                self.publish((frame,), "")
            cap.release()
            if not (self.is_file and got):  # a file simply loops
                self.publish(None, "camera lost, retrying" if got else "camera busy or missing")
                time.sleep(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="/dev/video0")
    p.add_argument("--model", required=True)
    a = p.parse_args()
    send(0, b"loading hand model")
    marker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=a.model), running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.6, min_tracking_confidence=0.6))
    cam = Camera(a.source)
    cam.start()
    stamp = 0
    while True:
        with cam.ready:
            fresh = cam.ready.wait(2)
            item, status, cam.frame = cam.frame, cam.status, None
        if item is None:
            # also how this process notices that the parent has gone: the write fails
            send(0, (status or ("" if fresh else "camera stalled")).encode())
            continue
        at, bgr = item
        begin = time.perf_counter()
        stamp = max(stamp + 1, int(at * 1000))
        # handedness labels are right for an unmirrored picture, so flip the results, not the input
        r = marker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), stamp)
        ms = (time.perf_counter() - begin) * 1000
        grey = cv2.flip(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 1)
        h, w = grey.shape
        body = [struct.pack("<dffHHB", at, ms, cam.fps, w, h, len(r.hand_landmarks))]
        for side, img, world in zip(r.handedness, r.hand_landmarks, r.hand_world_landmarks):
            body.append(struct.pack("<Bf", side[0].category_name == "Right", side[0].score))
            body.append(np.array([(1 - q.x, q.y, q.z) for q in img], "<f4").tobytes())
            body.append(np.array([(-q.x, q.y, q.z) for q in world], "<f4").tobytes())
        send(1, b"".join(body) + grey.tobytes())


try:
    main()
except (BrokenPipeError, KeyboardInterrupt):
    pass
