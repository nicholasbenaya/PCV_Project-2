import json
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

OBJECT_COLOR_PATH = Path("data/object_color.json")
HsvRange = Tuple[Tuple[int, int, int], Tuple[int, int, int]]


@dataclass
class TrackedEntity:
    label: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    centroid_px: Tuple[float, float]
    mask: Optional[np.ndarray]
    contour: Optional[np.ndarray]
    rotated_size_px: Tuple[float, float]
    source: str = "auto"


@dataclass
class _Component:
    mask: np.ndarray
    contour: np.ndarray
    bbox: Tuple[int, int, int, int]
    area: float
    disp_med: Optional[float]
    z_cm: Optional[float]


class MedianFlowBoxTracker:
    """Pelacak kotak ROI berbasis Shi-Tomasi corners dan Lucas-Kanade Optical Flow murni."""

    def __init__(self) -> None:
        self.prev_gray: Optional[np.ndarray] = None
        self.bbox: Optional[Tuple[float, float, float, float]] = None

    def init(self, frame_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        self.prev_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        x, y, w, h = bbox
        self.bbox = (float(x), float(y), float(max(w, 12)), float(max(h, 12)))

    def clear(self) -> None:
        self.prev_gray = None
        self.bbox = None

    def update(self, frame_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        if self.prev_gray is None or self.bbox is None:
            return None

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape[:2]
        x, y, w, h = self.bbox
        x0 = max(0, int(round(x)))
        y0 = max(0, int(round(y)))
        x1 = min(W, int(round(x + w)))
        y1 = min(H, int(round(y + h)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            self.prev_gray = gray
            return None

        roi_mask = np.zeros_like(self.prev_gray)
        roi_mask[y0:y1, x0:x1] = 255
        pts0 = cv2.goodFeaturesToTrack(
            self.prev_gray, maxCorners=80, qualityLevel=0.02, minDistance=4, mask=roi_mask
        )
        if pts0 is None or len(pts0) < 4:
            self.prev_gray = gray
            return (x0, y0, x1 - x0, y1 - y0)

        pts1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, pts0, None, winSize=(15, 15), maxLevel=2
        )
        pts0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.prev_gray, pts1, None, winSize=(15, 15), maxLevel=2
        )
        if pts1 is None or pts0_back is None:
            self.prev_gray = gray
            return (x0, y0, x1 - x0, y1 - y0)

        fb_err = np.linalg.norm(pts0.reshape(-1, 2) - pts0_back.reshape(-1, 2), axis=1)
        valid = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err < 2.5)
        p0 = pts0.reshape(-1, 2)[valid]
        p1 = pts1.reshape(-1, 2)[valid]

        if len(p0) >= 4:
            dx = float(np.median(p1[:, 0] - p0[:, 0]))
            dy = float(np.median(p1[:, 1] - p0[:, 1]))

            # Estimasi perubahan skala kotak ketika objek mendekat atau menjauh dari kamera.
            if len(p0) >= 6:
                idx_a, idx_b = np.triu_indices(min(len(p0), 25), k=1)
                d0 = np.linalg.norm(p0[idx_a] - p0[idx_b], axis=1)
                d1 = np.linalg.norm(p1[idx_a] - p1[idx_b], axis=1)
                keep = d0 > 4.0
                scale = float(np.median(d1[keep] / d0[keep])) if np.any(keep) else 1.0
                scale = float(np.clip(scale, 0.92, 1.08))
            else:
                scale = 1.0

            cx = x + 0.5 * w + dx
            cy = y + 0.5 * h + dy
            nw = float(np.clip(w * scale, 16.0, W - 4.0))
            nh = float(np.clip(h * scale, 16.0, H - 4.0))
            nx = float(np.clip(cx - 0.5 * nw, 0.0, W - nw))
            ny = float(np.clip(cy - 0.5 * nh, 0.0, H - nh))
            self.bbox = (nx, ny, nw, nh)

        self.prev_gray = gray
        bx, by, bw, bh = self.bbox
        return (int(round(bx)), int(round(by)), int(round(bw)), int(round(bh)))


HSV_OBJECT_PRESETS: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    "hijau": ((32, 55, 45), (88, 255, 255)),
    "biru": ((95, 65, 45), (132, 255, 255)),
    "kuning": ((18, 75, 60), (34, 255, 255)),
    "oranye": ((5, 85, 65), (18, 255, 255)),
    "merah": ((160, 70, 50), (179, 255, 255)),
    "ungu": ((128, 55, 45), (160, 255, 255)),
    "tumbler": ((0, 10, 96), (45, 45, 177)),
}


def _in_hsv_range(hsv: np.ndarray, hsv_range: HsvRange) -> np.ndarray:
    lo, hi = hsv_range
    mask = cv2.inRange(hsv, lo, hi)
    # Warna merah pada HSV OpenCV melingkar dari H=179 kembali ke H=0..10.
    if lo[0] >= 150 and hi[0] >= 175:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, (0, lo[1], lo[2]), (10, hi[1], hi[2])))
    return mask


def save_object_color(hsv_range: HsvRange, path: Path = OBJECT_COLOR_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lo, hi = hsv_range
    path.write_text(
        json.dumps({"lo": [int(v) for v in lo], "hi": [int(v) for v in hi]}),
        encoding="utf-8",
    )


def load_object_color(path: Path = OBJECT_COLOR_PATH) -> Optional[HsvRange]:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        lo = tuple(int(v) for v in raw["lo"])
        hi = tuple(int(v) for v in raw["hi"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if len(lo) != 3 or len(hi) != 3:
        return None
    return (lo, hi)  # type: ignore[return-value]


def bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def warp_entity(entity: TrackedEntity, H: np.ndarray, shape_hw: Tuple[int, int]) -> TrackedEntity:
    """Memindahkan kotak dan mask dari citra rektifikasi stereo ke citra undistort single kamera."""
    img_h, img_w = shape_hw
    x, y, w, h = entity.bbox
    H_f32 = np.asarray(H, dtype=np.float32)
    corners = np.array([[[x, y]], [[x + w, y]], [[x + w, y + h]], [[x, y + h]]], dtype=np.float32)
    pts = cv2.perspectiveTransform(corners, H_f32).reshape(-1, 2)
    x0 = int(np.clip(np.floor(pts[:, 0].min()), 0, img_w - 1))
    y0 = int(np.clip(np.floor(pts[:, 1].min()), 0, img_h - 1))
    x1 = int(np.clip(np.ceil(pts[:, 0].max()), x0 + 1, img_w))
    y1 = int(np.clip(np.ceil(pts[:, 1].max()), y0 + 1, img_h))
    c = cv2.perspectiveTransform(np.array([[entity.centroid_px]], dtype=np.float32), H_f32).reshape(2)
    mask = None
    if entity.mask is not None:
        mask = cv2.warpPerspective(entity.mask, H_f32, (img_w, img_h), flags=cv2.INTER_NEAREST)
    return TrackedEntity(
        label=entity.label,
        bbox=(x0, y0, x1 - x0, y1 - y0),
        centroid_px=(float(c[0]), float(c[1])),
        mask=mask,
        contour=None,
        rotated_size_px=(float(x1 - x0), float(y1 - y0)),
        source=entity.source,
    )


class ClassicalSceneDetector:
    """Detektor Mahasiswa dan Objek klasik: background median, kompensasi gain, validasi kedalaman stereo, dan kontur."""

    def __init__(
        self,
        color_preset: Optional[str] = None,
        min_area_frac: float = 0.0025,
        focal_px: Optional[float] = None,
        baseline_cm: Optional[float] = None,
        max_range_cm: float = 800.0,
        held_gap_cm: float = 20.0,
        hold_frames: int = 8,
        load_saved_color: bool = True,
    ) -> None:
        self.min_area_frac = min_area_frac
        self.focal_px = focal_px
        self.baseline_cm = baseline_cm
        self.max_range_cm = max_range_cm
        self.held_gap_cm = held_gap_cm
        self.hold_frames = hold_frames
        self.color_fg_ratio = 0.0

        self.bg_bgr: Optional[np.ndarray] = None
        self.bg_disp: Optional[np.ndarray] = None
        self.bg_status = ""
        self._bg_frames: List[np.ndarray] = []
        self._bg_disps: List[np.ndarray] = []
        self._bg_target = 0
        self._bg_start_time = 0.0
        self._bg_prev_small: Optional[np.ndarray] = None

        if color_preset in HSV_OBJECT_PRESETS:
            self.hsv_range: HsvRange = HSV_OBJECT_PRESETS[color_preset]
            self.use_hsv_object = True
        elif load_saved_color:
            saved = load_object_color()
            self.hsv_range = saved if saved is not None else HSV_OBJECT_PRESETS["hijau"]
            self.use_hsv_object = saved is not None
        else:
            self.hsv_range = HSV_OBJECT_PRESETS["hijau"]
            self.use_hsv_object = False

        self.obj_roi_tracker = MedianFlowBoxTracker()
        self.person_roi_tracker = MedianFlowBoxTracker()
        self._track: Dict[str, Optional[dict]] = {"person": None, "obj": None}

        self._kern_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._kern_open7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._kern_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self._kern_close_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._kern_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._kern_vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 21))

    @property
    def has_depth(self) -> bool:
        return self.focal_px is not None and self.baseline_cm is not None

    @property
    def min_disparity_px(self) -> float:
        if not self.has_depth:
            return 1.5
        return max(1.5, float(self.focal_px * self.baseline_cm / self.max_range_cm))

    @property
    def bg_ready(self) -> bool:
        return self.bg_bgr is not None

    @property
    def capturing_background(self) -> bool:
        return self._bg_target > 0

    def begin_background_capture(self, num_frames: int = 20, delay_sec: float = 3.0) -> None:
        self._bg_frames.clear()
        self._bg_disps.clear()
        self._bg_target = max(1, int(num_frames))
        self._bg_start_time = time.perf_counter() + max(0.0, float(delay_sec))
        self._bg_prev_small = None
        if delay_sec > 0.0:
            self.bg_status = f"Kosongkan area kamera: background direkam dalam {delay_sec:.1f} s"
        else:
            self.bg_status = f"Merekam background 0/{self._bg_target} (jangan masuk frame)"

    def _accumulate_background(self, frame: np.ndarray, disp: Optional[np.ndarray]) -> None:
        now = time.perf_counter()
        small_gray = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120), interpolation=cv2.INTER_AREA
        )
        moving = False
        if self._bg_prev_small is not None:
            diff = cv2.absdiff(small_gray, self._bg_prev_small)
            moving = float(np.mean(diff > 15)) > 0.01
        self._bg_prev_small = small_gray

        too_near = False
        if disp is not None and self.has_depth:
            z_est = (float(self.focal_px) * float(self.baseline_cm)) / np.maximum(disp, 1e-3)
            near_frac = float(np.mean((disp > self.min_disparity_px) & (z_est < 100.0)))
            too_near = near_frac > 0.08

        if moving or too_near:
            self._bg_frames.clear()
            self._bg_disps.clear()
            self._bg_start_time = max(self._bg_start_time, now + 1.0)
            self.bg_status = (
                "Ada objek terlalu dekat kamera (<1 m): keluar dari frame dulu"
                if too_near
                else "Keluar dari frame / tunggu diam: background ditunda"
            )
            return

        if now < self._bg_start_time:
            remaining = max(0.0, self._bg_start_time - now)
            self.bg_status = f"Kosongkan area kamera: background direkam dalam {remaining:.1f} s"
            return

        self._bg_frames.append(cv2.GaussianBlur(frame, (5, 5), 0))
        if disp is not None and self.has_depth:
            self._bg_disps.append(disp.astype(np.float32))

        n = len(self._bg_frames)
        self.bg_status = f"Merekam background {n}/{self._bg_target} (jangan masuk frame)"
        if n >= self._bg_target:
            bg = np.median(np.stack(self._bg_frames, axis=0), axis=0).astype(np.uint8)
            bg_disp: Optional[np.ndarray] = None
            if self._bg_disps:
                stack = np.stack(self._bg_disps, axis=0).astype(np.float32)
                stack[stack <= self.min_disparity_px] = np.nan
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med_disp = np.nanmedian(stack, axis=0)
                bg_disp = np.nan_to_num(med_disp, nan=0.0).astype(np.float32)
            self._apply_background(bg, bg_disp)
            self._bg_target = 0
            self._bg_frames.clear()
            self._bg_disps.clear()
            print("[OK] Background terekam")

    def set_background(self, frame: np.ndarray, disp: Optional[np.ndarray] = None) -> None:
        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        bg_disp: Optional[np.ndarray] = None
        if disp is not None and self.has_depth:
            bg_disp = cv2.medianBlur(disp.astype(np.float32), 5)
            bg_disp[bg_disp <= self.min_disparity_px] = 0.0
        self._apply_background(blur, bg_disp)

    def _apply_background(self, bg_blur: np.ndarray, bg_disp: Optional[np.ndarray]) -> None:
        self.bg_bgr = bg_blur
        self.bg_disp = bg_disp
        self._track = {"person": None, "obj": None}
        self.bg_status = ""

    def clear_background(self) -> None:
        self.bg_bgr = None
        self.bg_disp = None
        self._bg_target = 0
        self._bg_frames.clear()
        self._bg_disps.clear()
        self.bg_status = ""

    def pick_object_hsv_at(
        self,
        rect_left_bgr: np.ndarray,
        x: int,
        y: int,
        patch: int = 8,
        save_path: Path = OBJECT_COLOR_PATH,
    ) -> HsvRange:
        H, W = rect_left_bgr.shape[:2]
        x0, x1 = max(0, x - patch), min(W, x + patch + 1)
        y0, y1 = max(0, y - patch), min(H, y + patch + 1)
        hsv_patch = cv2.cvtColor(rect_left_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        p10, p50, p90 = np.percentile(hsv_patch.reshape(-1, 3), [10, 50, 90], axis=0)
        s_med = int(p50[1])
        if s_med >= 45:
            # Objek berwarna pekat: buka batas atas saturasi agar tahan variasi pencahayaan live.
            lo = (max(0, int(p10[0]) - 10), max(35, int(p10[1]) - 30), max(35, int(p10[2]) - 45))
            hi = (min(179, int(p90[0]) + 10), 255, min(255, int(p90[2]) + 60))
        else:
            # Objek netral/pastel bersaturasi rendah: batasi S dan V atas agar tidak bocor ke tembok terang.
            lo = (max(0, int(p10[0]) - 12), max(0, int(p10[1]) - 10), max(25, int(p10[2]) - 30))
            hi = (
                min(179, int(p90[0]) + 12),
                min(255, max(int(p90[1]) + 25, s_med + 35)),
                min(242, int(p90[2]) + 30),
            )
        self.hsv_range = (lo, hi)
        self.use_hsv_object = True
        save_object_color(self.hsv_range, path=save_path)
        return self.hsv_range

    def clear_object_color(self) -> None:
        self.use_hsv_object = False
        OBJECT_COLOR_PATH.unlink(missing_ok=True)

    def set_manual_object_roi(self, rect_left_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        self.obj_roi_tracker.init(rect_left_bgr, bbox)

    def set_manual_person_roi(self, rect_left_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        self.person_roi_tracker.init(rect_left_bgr, bbox)

    def reset_manual_rois(self) -> None:
        self.obj_roi_tracker.clear()
        self.person_roi_tracker.clear()
        self._track = {"person": None, "obj": None}

    @staticmethod
    def _entity_from_bbox(
        label: str,
        bbox: Tuple[int, int, int, int],
        shape_hw: Tuple[int, int],
        source: str = "manual",
    ) -> TrackedEntity:
        x, y, w, h = bbox
        mask = np.zeros(shape_hw, dtype=np.uint8)
        # Ambil bagian tengah 70% kotak agar piksel latar di sudut kotak tidak ikut terhitung kedalamannya.
        mx0 = x + int(0.15 * w)
        my0 = y + int(0.15 * h)
        mx1 = max(mx0 + 2, x + int(0.85 * w))
        my1 = max(my0 + 2, y + int(0.85 * h))
        mask[my0:my1, mx0:mx1] = 255
        return TrackedEntity(
            label=label,
            bbox=bbox,
            centroid_px=(x + 0.5 * w, y + 0.5 * h),
            mask=mask,
            contour=None,
            rotated_size_px=(float(w), float(h)),
            source=source,
        )

    def _color_and_subtle_foreground(self, blur: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        assert self.bg_bgr is not None
        # Kompensasi perubahan kecerahan global akibat auto-exposure webcam.
        med_blur = np.median(blur[::4, ::4].reshape(-1, 3), axis=0) + 1.0
        med_bg = np.median(self.bg_bgr[::4, ::4].reshape(-1, 3), axis=0) + 1.0
        gains = np.clip(med_blur / med_bg, 0.6, 1.6)
        bg_adj = np.clip(self.bg_bgr.astype(np.float32) * gains.reshape(1, 1, 3), 0, 255).astype(np.uint8)

        d_bgr = cv2.absdiff(blur, bg_adj)
        b_ch, g_ch, r_ch = cv2.split(d_bgr)
        max_bgr = cv2.max(b_ch, cv2.max(g_ch, r_ch))
        _, fg_bgr = cv2.threshold(max_bgr, 28, 255, cv2.THRESH_BINARY)

        lab_blur = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
        lab_bg = cv2.cvtColor(bg_adj, cv2.COLOR_BGR2LAB)
        d_ab = cv2.max(
            cv2.absdiff(lab_blur[:, :, 1], lab_bg[:, :, 1]),
            cv2.absdiff(lab_blur[:, :, 2], lab_bg[:, :, 2]),
        )
        _, fg_ab = cv2.threshold(d_ab, 10, 255, cv2.THRESH_BINARY)
        # Mask perubahan halus mencegah fluktuasi SGBM pada lantai/tembok polos yang warnanya tetap sama.
        subtle = (max_bgr >= 16) | (d_ab >= 7)
        return cv2.bitwise_or(fg_bgr, fg_ab), subtle

    def _color_foreground(self, blur: np.ndarray) -> np.ndarray:
        return self._color_and_subtle_foreground(blur)[0]

    def _component_from_contour(
        self,
        c: np.ndarray,
        shape_hw: Tuple[int, int],
        d_f: Optional[np.ndarray],
        valid: Optional[np.ndarray],
        clip_mask: Optional[np.ndarray] = None,
    ) -> _Component:
        mask = np.zeros(shape_hw, dtype=np.uint8)
        cv2.drawContours(mask, [c], -1, 255, thickness=-1)
        if clip_mask is not None:
            mask = cv2.bitwise_and(mask, clip_mask)
            bbox = cv2.boundingRect(mask)
            area = float(cv2.countNonZero(mask))
        else:
            bbox = cv2.boundingRect(c)
            area = float(cv2.contourArea(c))

        disp_med: Optional[float] = None
        z_cm: Optional[float] = None
        if d_f is not None and valid is not None and self.has_depth:
            vals = d_f[(mask > 0) & valid]
            if vals.size >= 30:
                med_val = float(np.median(vals))
                if med_val > self.min_disparity_px:
                    disp_med = med_val
                    z_cm = float(self.focal_px * self.baseline_cm / med_val)

        return _Component(
            mask=mask,
            contour=c,
            bbox=bbox,
            area=area,
            disp_med=disp_med,
            z_cm=z_cm,
        )

    def _build_components(
        self, fg: np.ndarray, d_f: Optional[np.ndarray], valid: Optional[np.ndarray]
    ) -> List[_Component]:
        H, W = fg.shape[:2]
        min_area = self.min_area_frac * float(H * W)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [
            self._component_from_contour(c, (H, W), d_f, valid)
            for c in cnts
            if cv2.contourArea(c) >= min_area
        ]

    def _pick_person(self, comps: List[_Component], img_h: int, img_w: int) -> Optional[_Component]:
        if not comps:
            return None
        prev = self._track["person"]
        prev_bbox = prev["bbox"] if prev is not None else None
        best: Optional[_Component] = None
        best_score = -1.0

        for comp in comps:
            _, _, w, h = comp.bbox
            if self.has_depth and comp.z_cm is not None:
                if (float(h) * comp.z_cm / self.focal_px) < 45.0:
                    continue
            else:
                if float(h) < 0.22 * float(img_h):
                    continue
            tall_bonus = 1.3 if h >= w else 1.0
            iou_bonus = (1.0 + 2.0 * bbox_iou(prev_bbox, comp.bbox)) if prev_bbox is not None else 1.0
            score = comp.area * tall_bonus * iou_bonus
            if score > best_score:
                best_score = score
                best = comp

        if best is not None:
            return best
        large = [c for c in comps if c.area >= 0.03 * float(img_h * img_w)]
        return max(large, key=lambda c: c.area) if large else None

    def _refine_person_columns(
        self,
        pc: Optional[_Component],
        d_f: Optional[np.ndarray],
        valid: Optional[np.ndarray],
    ) -> Optional[_Component]:
        if pc is None:
            return None
        m = pc.mask > 0
        if self.has_depth and d_f is not None and valid is not None:
            vals = d_f[m & valid]
            if vals.size >= 80:
                d_ref = float(np.percentile(vals, 60))
                if d_ref > self.min_disparity_px:
                    m = m & ((~valid) | (d_f >= 0.80 * d_ref))

        col_h = m.sum(axis=0)
        peak = int(col_h.max())
        if peak < 40:
            return pc
        # Potong jembatan horizontal tipis (pantulan lantai atau lengan terentang) dari kotak utama mahasiswa.
        active = col_h >= max(24, int(0.22 * peak))
        best_run: Optional[Tuple[int, int]] = None
        best_mass = -1
        in_run = False
        start_x = 0
        for col_idx in range(len(active) + 1):
            is_on = bool(active[col_idx]) if col_idx < len(active) else False
            if is_on and not in_run:
                start_x = col_idx
                in_run = True
            elif not is_on and in_run:
                mass = int(col_h[start_x:col_idx].sum())
                if mass > best_mass:
                    best_mass = mass
                    best_run = (start_x, col_idx)
                in_run = False
        if best_run is None:
            return pc

        trimmed = np.zeros_like(pc.mask)
        trimmed[:, best_run[0] : best_run[1]] = (m[:, best_run[0] : best_run[1]].astype(np.uint8)) * 255
        trimmed = cv2.morphologyEx(trimmed, cv2.MORPH_OPEN, self._kern_open)
        trimmed = cv2.morphologyEx(trimmed, cv2.MORPH_CLOSE, self._kern_close)
        cnts, _ = cv2.findContours(trimmed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return pc
        return self._component_from_contour(max(cnts, key=cv2.contourArea), pc.mask.shape[:2], d_f, valid)

    def _held_object(
        self,
        person: _Component,
        fg_full: np.ndarray,
        d_f: Optional[np.ndarray],
        valid: Optional[np.ndarray],
    ) -> Optional[_Component]:
        if not self.has_depth or d_f is None or valid is None or person.z_cm is None:
            return None
        z_near = person.z_cm - self.held_gap_cm
        if z_near <= 20.0:
            return None
        # Sertakan siluet penuh yang terhubung ke badan (termasuk lengan yang terentang ke samping).
        _, labels = cv2.connectedComponents(fg_full)
        ov_labels = np.unique(labels[(person.mask > 0) & (labels > 0)])
        full_body = (
            (np.isin(labels, ov_labels).astype(np.uint8) * 255) if ov_labels.size > 0 else person.mask
        )

        H, W = fg_full.shape[:2]
        x, y, w, h = cv2.boundingRect(person.mask)
        hand_band = np.zeros_like(full_body)
        y0 = max(0, y + int(0.12 * h))
        y1 = min(H, y + int(0.75 * h))
        x0 = max(0, x - int(1.2 * w))
        x1 = min(W, x + w + int(1.2 * w))
        hand_band[y0:y1, x0:x1] = full_body[y0:y1, x0:x1]

        d_thr = float(self.focal_px * self.baseline_cm / z_near)
        near = ((hand_band > 0) & valid & (d_f > d_thr)).astype(np.uint8) * 255
        near = cv2.morphologyEx(near, cv2.MORPH_OPEN, self._kern_open)
        near = cv2.morphologyEx(near, cv2.MORPH_CLOSE, self._kern_close_small)
        cnts, _ = cv2.findContours(near, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_a = max(200.0, 0.01 * person.area)
        max_a = 0.25 * person.area
        valid_cnts = [c for c in cnts if min_a <= cv2.contourArea(c) <= max_a]
        if not valid_cnts:
            return None
        best_c = max(valid_cnts, key=cv2.contourArea)
        return self._component_from_contour(best_c, near.shape[:2], d_f, valid, clip_mask=full_body)

    def _hsv_object(
        self,
        blur: np.ndarray,
        fg: np.ndarray,
        d_f: Optional[np.ndarray],
        valid: Optional[np.ndarray],
        person: Optional[_Component] = None,
    ) -> Optional[_Component]:
        H, W = fg.shape[:2]
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        low_sat = self.hsv_range[0][1] < 40
        fg_gate = cv2.dilate(fg, self._kern_close_small)
        hsv_mask = cv2.bitwise_and(_in_hsv_range(hsv, self.hsv_range), fg_gate)

        if person is not None:
            x, y, w, h = person.bbox
            zone = np.zeros_like(hsv_mask)
            y0, y1 = max(0, y), min(H, y + int(0.80 * h))
            x0, x1 = max(0, x - int(1.3 * w)), min(W, x + w + int(1.3 * w))
            zone[y0:y1, x0:x1] = 255
            hsv_mask = cv2.bitwise_and(hsv_mask, zone)

            if self.has_depth and d_f is not None and valid is not None and person.z_cm is not None:
                d_min_o = float(self.focal_px * self.baseline_cm / (person.z_cm + 20.0))
                if low_sat:
                    torso_core = cv2.erode(
                        person.mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                    )
                    d_front = float(self.focal_px * self.baseline_cm / max(20.0, person.z_cm - 10.0))
                    ok_depth = valid & (d_f >= d_min_o) & ((torso_core == 0) | (d_f >= d_front))
                else:
                    ok_depth = valid & (d_f >= d_min_o)
                hsv_mask[~ok_depth] = 0

        hsv_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_OPEN, self._kern_open)
        hsv_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_CLOSE, self._kern_close_small)
        cnts, _ = cv2.findContours(hsv_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_a = 220.0 if low_sat else max(120.0, 0.25 * self.min_area_frac * float(H * W))
        max_a = 0.28 * person.area if person is not None else 0.35 * float(H * W)

        candidates: List[_Component] = []
        for c in cnts:
            ca = cv2.contourArea(c)
            if not (min_a <= ca <= max_a):
                continue
            comp = self._component_from_contour(c, (H, W), d_f, valid)
            _, _, cw, ch = comp.bbox
            aspect = float(cw) / max(float(ch), 1.0)
            if not (0.20 <= aspect <= 4.5):
                continue
            if person is not None and ch > int(0.55 * person.bbox[3]):
                continue
            if self.has_depth and comp.z_cm is not None:
                sz_cm = float(max(cw, ch)) * comp.z_cm / float(self.focal_px)
                lo_cm, hi_cm = (11.0, 65.0) if low_sat else (4.0, 80.0)
                if not (lo_cm <= sz_cm <= hi_cm):
                    continue
            candidates.append(comp)
        return max(candidates, key=lambda c: c.area) if candidates else None

    def _separate_object(self, comps: List[_Component], person: Optional[_Component]) -> Optional[_Component]:
        person_dil: Optional[np.ndarray] = None
        if person is not None:
            person_dil = cv2.dilate(person.mask, self._kern_dilate)

        candidates: List[_Component] = []
        for comp in comps:
            if comp is person:
                continue
            if person_dil is not None:
                comp_pixels = max(1, cv2.countNonZero(comp.mask))
                overlap = cv2.countNonZero(cv2.bitwise_and(comp.mask, person_dil))
                if overlap > 0.5 * comp_pixels:
                    continue
            if self.has_depth and person is not None and person.z_cm is not None:
                if comp.z_cm is None or comp.z_cm > person.z_cm + 100.0:
                    continue
            _, _, w, h = comp.bbox
            if self.has_depth and comp.z_cm is not None:
                size_cm = float(max(w, h)) * comp.z_cm / float(self.focal_px)
                if not (3.0 <= size_cm <= 120.0):
                    continue
            elif person is not None and comp.area > 0.6 * person.area:
                continue
            candidates.append(comp)
        return max(candidates, key=lambda c: c.area) if candidates else None

    @staticmethod
    def _entity_from_component(
        label: str, comp: _Component, mask: Optional[np.ndarray] = None
    ) -> TrackedEntity:
        use_mask = mask if mask is not None else comp.mask
        x, y, w, h = cv2.boundingRect(use_mask) if mask is not None else comp.bbox
        M = cv2.moments(use_mask, binaryImage=True)
        if M["m00"] > 1e-5:
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
        else:
            cx = x + 0.5 * w
            cy = y + 0.5 * h
        (_, _), (rw, rh), _ = cv2.minAreaRect(comp.contour)
        rot_w = float(min(rw, rh)) if rw > 0 and rh > 0 else float(w)
        rot_h = float(max(rw, rh)) if rw > 0 and rh > 0 else float(h)
        return TrackedEntity(
            label=label,
            bbox=(x, y, w, h),
            centroid_px=(cx, cy),
            mask=use_mask,
            contour=comp.contour,
            rotated_size_px=(rot_w, rot_h),
            source="auto",
        )

    def _stabilize(self, key: str, entity: Optional[TrackedEntity]) -> Optional[TrackedEntity]:
        prev = self._track[key]
        if entity is None:
            if prev is not None and prev["misses"] < self.hold_frames:
                prev["misses"] += 1
                return prev["entity"]
            self._track[key] = None
            return None

        if entity.source == "manual":
            self._track[key] = {
                "entity": entity,
                "bbox": tuple(float(v) for v in entity.bbox),
                "misses": 0,
            }
            return entity

        new_bbox = tuple(float(v) for v in entity.bbox)
        if prev is not None and prev["entity"].source != "manual" and bbox_iou(prev["bbox"], new_bbox) > 0.2:
            sm_bbox = tuple(0.55 * n + 0.45 * o for n, o in zip(new_bbox, prev["bbox"]))
        else:
            sm_bbox = new_bbox
        rounded = (int(round(sm_bbox[0])), int(round(sm_bbox[1])), int(round(sm_bbox[2])), int(round(sm_bbox[3])))
        stabilized = replace(entity, bbox=rounded)
        self._track[key] = {"entity": stabilized, "bbox": sm_bbox, "misses": 0}
        return stabilized

    def detect(
        self, frame_bgr: np.ndarray, disp_px: Optional[np.ndarray] = None
    ) -> Tuple[Optional[TrackedEntity], Optional[TrackedEntity], np.ndarray]:
        shape_hw = frame_bgr.shape[:2]
        if self.capturing_background:
            self._accumulate_background(frame_bgr, disp_px)
            return None, None, np.zeros_like(frame_bgr)

        person_entity: Optional[TrackedEntity] = None
        obj_entity: Optional[TrackedEntity] = None

        manual_person_box = self.person_roi_tracker.update(frame_bgr)
        if manual_person_box is not None:
            person_entity = self._entity_from_bbox("MAHASISWA [MANUAL]", manual_person_box, shape_hw, source="manual")

        manual_obj_box = self.obj_roi_tracker.update(frame_bgr)
        if manual_obj_box is not None:
            obj_entity = self._entity_from_bbox("OBJEK [MANUAL]", manual_obj_box, shape_hw, source="manual")

        if not self.bg_ready:
            if person_entity is None and obj_entity is None:
                self.bg_status = "Background belum ada: tekan [B] lalu kosongkan area kamera"
            else:
                self.bg_status = ""
            return (
                self._stabilize("person", person_entity),
                self._stabilize("obj", obj_entity),
                np.zeros_like(frame_bgr),
            )

        self.bg_status = ""
        blur = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
        fg, subtle_change = self._color_and_subtle_foreground(blur)

        d_f: Optional[np.ndarray] = None
        valid: Optional[np.ndarray] = None
        depth_gated = False
        if disp_px is not None and self.has_depth:
            d_f = cv2.medianBlur(disp_px.astype(np.float32), 5)
            valid = d_f > self.min_disparity_px
            if self.bg_disp is not None:
                depth_gated = True
                bg_valid = self.bg_disp > self.min_disparity_px
                both = valid & bg_valid
                tol = np.maximum(1.5, 0.06 * self.bg_disp)
                margin = np.maximum(2.0, 0.12 * self.bg_disp)
                closer = (both & (d_f > self.bg_disp + margin) & subtle_change).astype(np.uint8) * 255
                closer = cv2.morphologyEx(closer, cv2.MORPH_OPEN, self._kern_open7)
                same = both & (np.abs(d_f - self.bg_disp) <= tol)
                farther = both & (d_f < self.bg_disp - tol)
                self.color_fg_ratio = float(np.mean(fg[both] > 0)) if np.any(both) else 0.0
                if self.color_fg_ratio > 0.30:
                    # Warna latar berubah terlalu luas (auto-exposure, cahaya, pintu): andalkan kedalaman saja.
                    fg = closer
                else:
                    fg[same] = 0
                    fg[farther] = 0
                    fg = cv2.bitwise_or(fg, closer)

        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kern_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._kern_close)
        # Hapus garis horizontal tipis akibat noise SGBM agar kotak mahasiswa tidak melebar ke samping.
        fg_person = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kern_vertical) if depth_gated else fg

        person_comps = self._build_components(fg_person, d_f, valid)
        comps = self._build_components(fg, d_f, valid)
        person_comp = self._pick_person(person_comps, shape_hw[0], shape_hw[1]) if person_entity is None else None
        if person_comp is not None:
            person_comp = self._refine_person_columns(person_comp, d_f, valid)

        obj_comp: Optional[_Component] = None
        if obj_entity is None:
            if self.use_hsv_object:
                # Saat preset HSV atau warna [K] aktif, hanya terima objek yang sesuai warna tersebut.
                obj_comp = self._hsv_object(blur, fg, d_f, valid, person=person_comp)
            else:
                if person_comp is not None:
                    obj_comp = self._held_object(person_comp, fg, d_f, valid)
                if obj_comp is None:
                    obj_comp = self._separate_object(comps, person_comp)

        if obj_entity is None and obj_comp is not None:
            obj_entity = self._entity_from_component("OBJEK", obj_comp)

        if person_entity is None and person_comp is not None:
            person_mask = person_comp.mask
            if obj_entity is not None and obj_entity.mask is not None:
                obj_dil = cv2.dilate(obj_entity.mask, self._kern_dilate, iterations=1)
                trimmed = cv2.bitwise_and(person_mask, cv2.bitwise_not(obj_dil))
                if cv2.countNonZero(trimmed) >= 100:
                    person_mask = trimmed
            person_entity = self._entity_from_component("MAHASISWA", person_comp, mask=person_mask)

        person_entity = self._stabilize("person", person_entity)
        obj_entity = self._stabilize("obj", obj_entity)

        debug_mask = cv2.cvtColor((fg // 3), cv2.COLOR_GRAY2BGR)
        if person_entity is not None and person_entity.mask is not None:
            person_col = np.zeros_like(debug_mask)
            person_col[:] = (255, 165, 50)
            cv2.copyTo(person_col, person_entity.mask, debug_mask)
        if obj_entity is not None and obj_entity.mask is not None:
            obj_col = np.zeros_like(debug_mask)
            obj_col[:] = (70, 235, 95)
            cv2.copyTo(obj_col, obj_entity.mask, debug_mask)

        return person_entity, obj_entity, debug_mask
