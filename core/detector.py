from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass
class TrackedEntity:
    label: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    centroid_px: Tuple[float, float]
    mask: Optional[np.ndarray]
    contour: Optional[np.ndarray]
    rotated_size_px: Tuple[float, float]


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
}


class ClassicalSceneDetector:
    """Detektor siluet Mahasiswa dan Objek murni berbasis segmentasi warna, absdiff, dan kontur."""

    def __init__(self, color_preset: str = "hijau", min_area_px: int = 900) -> None:
        self.min_area_px = min_area_px
        self.bg_lab: Optional[np.ndarray] = None
        self.bg_bgr: Optional[np.ndarray] = None
        self.mog2 = cv2.createBackgroundSubtractorMOG2(history=250, varThreshold=30, detectShadows=False)
        self.hsv_range = HSV_OBJECT_PRESETS.get(color_preset, HSV_OBJECT_PRESETS["hijau"])
        self.use_hsv_object = True

        self.obj_roi_tracker = MedianFlowBoxTracker()
        self.person_roi_tracker = MedianFlowBoxTracker()

        self._kern_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._kern_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._kern_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def set_background(self, rect_left_bgr: np.ndarray) -> None:
        blur = cv2.GaussianBlur(rect_left_bgr, (5, 5), 0)
        self.bg_bgr = blur
        self.bg_lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)

    def clear_background(self) -> None:
        self.bg_bgr = None
        self.bg_lab = None

    def pick_object_hsv_at(self, rect_left_bgr: np.ndarray, x: int, y: int, patch: int = 9) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        H, W = rect_left_bgr.shape[:2]
        x0, x1 = max(0, x - patch), min(W, x + patch + 1)
        y0, y1 = max(0, y - patch), min(H, y + patch + 1)
        hsv_patch = cv2.cvtColor(rect_left_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        med = np.median(hsv_patch.reshape(-1, 3), axis=0)
        h_val, s_val, v_val = int(med[0]), int(med[1]), int(med[2])
        lo = (max(0, h_val - 14), max(35, s_val - 65), max(35, v_val - 75))
        hi = (min(179, h_val + 14), 255, 255)
        self.hsv_range = (lo, hi)
        self.use_hsv_object = True
        return self.hsv_range

    def set_manual_object_roi(self, rect_left_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        self.obj_roi_tracker.init(rect_left_bgr, bbox)

    def set_manual_person_roi(self, rect_left_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        self.person_roi_tracker.init(rect_left_bgr, bbox)

    def reset_manual_rois(self) -> None:
        self.obj_roi_tracker.clear()
        self.person_roi_tracker.clear()

    def _skin_mask(self, bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCR_CB)
        skin = cv2.inRange(ycrcb, (45, 133, 77), (250, 177, 128))
        return cv2.morphologyEx(skin, cv2.MORPH_OPEN, self._kern_open)

    def _foreground_mask(self, blur_bgr: np.ndarray) -> np.ndarray:
        if self.bg_bgr is not None and self.bg_lab is not None:
            d_bgr = cv2.absdiff(blur_bgr, self.bg_bgr)
            b_ch, g_ch, r_ch = cv2.split(d_bgr)
            max_bgr = cv2.max(b_ch, cv2.max(g_ch, r_ch))
            _, fg_bgr = cv2.threshold(max_bgr, 22, 255, cv2.THRESH_BINARY)

            lab = cv2.cvtColor(blur_bgr, cv2.COLOR_BGR2LAB)
            d_lab = cv2.absdiff(lab, self.bg_lab)
            _, a_ch, b_lab_ch = cv2.split(d_lab)
            max_ab = cv2.max(a_ch, b_lab_ch)
            _, fg_ab = cv2.threshold(max_ab, 12, 255, cv2.THRESH_BINARY)
            fg = cv2.bitwise_or(fg_bgr, fg_ab)
        else:
            fg = self.mog2.apply(blur_bgr, learningRate=0.002)
            fg = cv2.bitwise_or(fg, self._skin_mask(blur_bgr))

        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kern_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._kern_close)
        return fg

    @staticmethod
    def _entity_from_contour(label: str, cnt: np.ndarray, shape_hw: Tuple[int, int]) -> TrackedEntity:
        x, y, w, h = cv2.boundingRect(cnt)
        M = cv2.moments(cnt)
        if M["m00"] > 1e-5:
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
        else:
            cx = x + 0.5 * w
            cy = y + 0.5 * h

        mask = np.zeros(shape_hw, dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, thickness=-1)
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        rot_w = float(min(rw, rh)) if rw > 0 and rh > 0 else float(w)
        rot_h = float(max(rw, rh)) if rw > 0 and rh > 0 else float(h)
        return TrackedEntity(
            label=label,
            bbox=(x, y, w, h),
            centroid_px=(cx, cy),
            mask=mask,
            contour=cnt,
            rotated_size_px=(rot_w, rot_h),
        )

    @staticmethod
    def _entity_from_bbox(label: str, bbox: Tuple[int, int, int, int], shape_hw: Tuple[int, int]) -> TrackedEntity:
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
        )

    def detect(self, rect_left_bgr: np.ndarray) -> Tuple[Optional[TrackedEntity], Optional[TrackedEntity], np.ndarray]:
        shape_hw = rect_left_bgr.shape[:2]
        blur = cv2.GaussianBlur(rect_left_bgr, (5, 5), 0)
        fg_mask = self._foreground_mask(blur)
        skin_mask = self._skin_mask(blur)

        obj_entity: Optional[TrackedEntity] = None
        person_entity: Optional[TrackedEntity] = None

        manual_obj_box = self.obj_roi_tracker.update(rect_left_bgr)
        if manual_obj_box is not None:
            obj_entity = self._entity_from_bbox("OBJEK", manual_obj_box, shape_hw)

        manual_person_box = self.person_roi_tracker.update(rect_left_bgr)
        if manual_person_box is not None:
            person_entity = self._entity_from_bbox("MAHASISWA", manual_person_box, shape_hw)

        # Pisahkan objek via HSV lebih dulu agar tetap terdeteksi mandiri saat dipegang di depan baju mahasiswa.
        if obj_entity is None and self.use_hsv_object:
            hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
            lo, hi = self.hsv_range
            hsv_mask = cv2.inRange(hsv, lo, hi)
            if self.bg_bgr is not None:
                hsv_mask = cv2.bitwise_and(hsv_mask, fg_mask)
            hsv_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_OPEN, self._kern_open)
            hsv_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_CLOSE, self._kern_close)
            cnts_obj, _ = cv2.findContours(hsv_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid_obj = [c for c in cnts_obj if cv2.contourArea(c) >= self.min_area_px]
            if valid_obj:
                best_obj_cnt = max(valid_obj, key=cv2.contourArea)
                obj_entity = self._entity_from_contour("OBJEK", best_obj_cnt, shape_hw)

        # Kurangi mask objek dari foreground mask supaya siluet mahasiswa tidak menyatu dengan objek yang dipegang.
        fg_for_person = fg_mask.copy()
        if obj_entity is not None and obj_entity.mask is not None:
            obj_dil = cv2.dilate(obj_entity.mask, self._kern_dilate, iterations=1)
            fg_for_person = cv2.bitwise_and(fg_for_person, cv2.bitwise_not(obj_dil))

        cnts_fg, _ = cv2.findContours(fg_for_person, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_fg = [c for c in cnts_fg if cv2.contourArea(c) >= self.min_area_px]

        if person_entity is None and valid_fg:
            best_person_cnt = None
            best_score = -1.0
            for c in valid_fg:
                area = cv2.contourArea(c)
                x, y, w, h = cv2.boundingRect(c)
                top_h = max(1, int(0.45 * h))
                skin_pixels = int(np.count_nonzero(skin_mask[y : y + top_h, x : x + w]))
                skin_ratio = skin_pixels / float(max(w * top_h, 1))
                aspect_bonus = 1.35 if (h / float(max(w, 1))) >= 1.1 else 1.0
                score = area * aspect_bonus * (1.0 + 3.5 * min(skin_ratio, 0.35))
                if score > best_score:
                    best_score = score
                    best_person_cnt = c

            if best_person_cnt is not None:
                person_entity = self._entity_from_contour("MAHASISWA", best_person_cnt, shape_hw)
                valid_fg = [c for c in valid_fg if c is not best_person_cnt]

        # Kontur sisa terbesar dipakai sebagai objek apabila target tidak memiliki warna HSV mencolok.
        if obj_entity is None and valid_fg:
            fallback_cnt = max(valid_fg, key=cv2.contourArea)
            obj_entity = self._entity_from_contour("OBJEK", fallback_cnt, shape_hw)

        debug_mask = cv2.cvtColor((fg_mask // 3), cv2.COLOR_GRAY2BGR)
        if person_entity is not None and person_entity.mask is not None:
            person_col = np.zeros_like(debug_mask)
            person_col[:] = (255, 165, 50)
            cv2.copyTo(person_col, person_entity.mask, debug_mask)
        if obj_entity is not None and obj_entity.mask is not None:
            obj_col = np.zeros_like(debug_mask)
            obj_col[:] = (70, 235, 95)
            cv2.copyTo(obj_col, obj_entity.mask, debug_mask)

        return person_entity, obj_entity, debug_mask
