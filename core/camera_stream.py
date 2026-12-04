import platform
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np


def parse_source(src: str) -> Union[int, str]:
    s = str(src).strip()
    if s.isdigit():
        return int(s)
    return s


def open_capture(source: Union[int, str], width: int = 640, height: int = 480) -> cv2.VideoCapture:
    if isinstance(source, int) and platform.system() == "Windows":
        # MSMF dengan MJPG memungkinkan dua webcam USB identik aktif bersamaan melalui satu USB-C hub.
        cap = cv2.VideoCapture(source, cv2.CAP_MSMF)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)

    if isinstance(source, int) and cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class StereoVideoStream:
    """Membaca stream pasangan frame kiri-kanan dari 2 kamera, 2 video, atau 1 sumber side-by-side."""

    def __init__(
        self,
        left_src: Optional[Union[int, str]] = None,
        right_src: Optional[Union[int, str]] = None,
        sbs_src: Optional[Union[int, str]] = None,
        width: int = 640,
        height: int = 480,
        loop_video: bool = True,
    ):
        self.width = width
        self.height = height
        self.loop_video = loop_video
        self.sbs_mode = sbs_src is not None
        self.left_src = left_src
        self.right_src = right_src
        self.sbs_src = sbs_src
        self._swap_sbs = False

        if self.sbs_mode:
            self.cap_sbs = open_capture(sbs_src, width * 2, height)
            self.cap_left = None
            self.cap_right = None
            self.is_file = isinstance(sbs_src, str) and not str(sbs_src).startswith(("http://", "https://", "rtsp://"))
        else:
            if left_src is None or right_src is None:
                raise ValueError("Sumber kamera/video kiri dan kanan harus diisi.")
            self.cap_sbs = None
            self.cap_left = open_capture(left_src, width, height)
            self.cap_right = open_capture(right_src, width, height)
            self.is_file = (
                isinstance(left_src, str)
                and not str(left_src).startswith(("http://", "https://", "rtsp://"))
            )

    def is_opened(self) -> bool:
        if self.sbs_mode:
            return self.cap_sbs is not None and self.cap_sbs.isOpened()
        return (
            self.cap_left is not None
            and self.cap_right is not None
            and self.cap_left.isOpened()
            and self.cap_right.isOpened()
        )

    def read(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        if self.sbs_mode:
            ok, frame = self.cap_sbs.read()
            if not ok or frame is None:
                if self.is_file and self.loop_video:
                    self.cap_sbs.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self.cap_sbs.read()
                if not ok or frame is None:
                    return False, None, None
            h, w = frame.shape[:2]
            mid = w // 2
            left = cv2.resize(frame[:, :mid], (self.width, self.height))
            right = cv2.resize(frame[:, mid:], (self.width, self.height))
            if self._swap_sbs:
                return True, right, left
            return True, left, right

        # grab() both cameras first so retrieval timestamps stay tightly synchronized.
        ok_l = self.cap_left.grab()
        ok_r = self.cap_right.grab()
        if not (ok_l and ok_r):
            if self.is_file and self.loop_video:
                self.cap_left.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.cap_right.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok_l = self.cap_left.grab()
                ok_r = self.cap_right.grab()
            if not (ok_l and ok_r):
                return False, None, None

        ret_l, left = self.cap_left.retrieve()
        ret_r, right = self.cap_right.retrieve()
        if not (ret_l and ret_r) or left is None or right is None:
            return False, None, None

        if (left.shape[1], left.shape[0]) != (self.width, self.height):
            left = cv2.resize(left, (self.width, self.height))
        if (right.shape[1], right.shape[0]) != (self.width, self.height):
            right = cv2.resize(right, (self.width, self.height))
        return True, left, right

    def swap(self) -> None:
        if self.sbs_mode:
            self._swap_sbs = not self._swap_sbs
            return
        self.cap_left, self.cap_right = self.cap_right, self.cap_left
        self.left_src, self.right_src = self.right_src, self.left_src

    def release(self) -> None:
        for cap in (self.cap_sbs, self.cap_left, self.cap_right):
            if cap is not None:
                cap.release()


class FPSMeter:
    """Penghitung FPS terhaluskan EMA dan durasi pemrosesan per frame (ms)."""

    def __init__(self, alpha: float = 0.15):
        self.alpha = alpha
        self.fps_ema: float = 0.0
        self.frame_ms_ema: float = 0.0
        self._last_tick: Optional[float] = None
        self.samples: list[float] = []

    def tick_frame(self) -> Tuple[float, float]:
        now = time.perf_counter()
        if self._last_tick is not None:
            dt = max(now - self._last_tick, 1e-6)
            inst_fps = 1.0 / dt
            inst_ms = dt * 1000.0
            if self.fps_ema == 0.0:
                self.fps_ema = inst_fps
                self.frame_ms_ema = inst_ms
            else:
                self.fps_ema = (1.0 - self.alpha) * self.fps_ema + self.alpha * inst_fps
                self.frame_ms_ema = (1.0 - self.alpha) * self.frame_ms_ema + self.alpha * inst_ms
            self.samples.append(inst_fps)
        self._last_tick = now
        return self.fps_ema, self.frame_ms_ema

    def update_from_duration(self, elapsed_sec: float) -> Tuple[float, float]:
        dt = max(elapsed_sec, 1e-6)
        inst_fps = 1.0 / dt
        inst_ms = dt * 1000.0
        if self.fps_ema == 0.0:
            self.fps_ema = inst_fps
            self.frame_ms_ema = inst_ms
        else:
            self.fps_ema = (1.0 - self.alpha) * self.fps_ema + self.alpha * inst_fps
            self.frame_ms_ema = (1.0 - self.alpha) * self.frame_ms_ema + self.alpha * inst_ms
        self.samples.append(inst_fps)
        return self.fps_ema, self.frame_ms_ema

    @property
    def mean_fps(self) -> float:
        if not self.samples:
            return 0.0
        return float(np.mean(self.samples))
