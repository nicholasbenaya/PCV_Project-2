from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from core.calibration_io import StereoCalibrationData
from core.detector import TrackedEntity


@dataclass
class Measurement3D:
    label: str
    bbox: Tuple[int, int, int, int]
    centroid_px: Tuple[float, float]
    disparity_px: float
    distance_z_cm: float
    width_cm: float
    height_cm: float
    depth_span_cm: float
    xyz_cm: Tuple[float, float, float]
    truncated: bool = False


class StereoDepthEngine:
    """Mesin rektifikasi epipolar, pencocokan disparitas (SGBM/BM + template epipolar), dan triangulasi metrik 3D."""

    def __init__(
        self,
        calib: StereoCalibrationData,
        matcher_type: str = "sgbm",
        num_disparities: int = 128,
        block_size: int = 5,
        proc_scale: float = 0.5,
        max_range_cm: float = 800.0,
    ) -> None:
        self.calib = calib
        self.proc_scale = float(np.clip(proc_scale, 0.25, 1.0))
        self.max_range_cm = float(max_range_cm)
        self.min_valid_disp = max(1.5, calib.focal_px * calib.baseline_cm / self.max_range_cm)
        self.num_disparities = max(32, (num_disparities // 16) * 16)
        scaled_disp = int(round(self.num_disparities * self.proc_scale))
        self._scaled_num_disp = max(16, (scaled_disp // 16) * 16)
        self.block_size = block_size if block_size % 2 == 1 else block_size + 1
        self.matcher_type = matcher_type
        self._build_matcher(matcher_type)
        self._erode_kern = np.ones((5, 5), dtype=np.uint8)

    def _build_matcher(self, matcher_type: str) -> None:
        self.matcher_type = matcher_type.lower()
        nd = self._scaled_num_disp
        if self.matcher_type == "bm":
            bm_block = max(9, self.block_size)
            if bm_block % 2 == 0:
                bm_block += 1
            self.matcher = cv2.StereoBM_create(numDisparities=nd, blockSize=bm_block)
        else:
            b = self.block_size
            self.matcher = cv2.StereoSGBM_create(
                minDisparity=0,
                numDisparities=nd,
                blockSize=b,
                P1=8 * b * b,
                P2=32 * b * b,
                disp12MaxDiff=2,
                uniquenessRatio=6,
                speckleWindowSize=100,
                speckleRange=2,
                preFilterCap=31,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
            )

    def toggle_matcher(self) -> str:
        next_mode = "bm" if self.matcher_type == "sgbm" else "sgbm"
        self._build_matcher(next_mode)
        return self.matcher_type.upper()

    def rectify_pair(self, raw_left: np.ndarray, raw_right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rect_l = cv2.remap(raw_left, self.calib.map1x, self.calib.map1y, cv2.INTER_LINEAR)
        rect_r = cv2.remap(raw_right, self.calib.map2x, self.calib.map2y, cv2.INTER_LINEAR)
        return rect_l, rect_r

    def compute_disparity(self, rect_left: np.ndarray, rect_right: np.ndarray) -> np.ndarray:
        H, W = rect_left.shape[:2]
        if self.proc_scale < 0.99:
            sw = max(32, int(round(W * self.proc_scale)))
            sh = max(32, int(round(H * self.proc_scale)))
            small_l = cv2.resize(rect_left, (sw, sh), interpolation=cv2.INTER_AREA)
            small_r = cv2.resize(rect_right, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            small_l, small_r = rect_left, rect_right

        g_l = cv2.cvtColor(small_l, cv2.COLOR_BGR2GRAY)
        g_r = cv2.cvtColor(small_r, cv2.COLOR_BGR2GRAY)
        mean_l, std_l = cv2.meanStdDev(g_l)
        mean_r, std_r = cv2.meanStdDev(g_r)
        # Samakan kecerahan kamera kanan ke kiri karena dua webcam melakukan auto-exposure terpisah.
        gain = float(np.clip(float(std_l[0, 0]) / max(float(std_r[0, 0]), 1e-3), 0.7, 1.4))
        offset = float(mean_l[0, 0]) - gain * float(mean_r[0, 0])
        g_r = cv2.convertScaleAbs(g_r, alpha=gain, beta=offset)
        disp_raw = self.matcher.compute(g_l, g_r)

        disp_small = disp_raw.astype(np.float32) / 16.0
        if self.proc_scale < 0.99:
            scale_back = float(W) / float(small_l.shape[1])
            disp_full = cv2.resize(disp_small, (W, H), interpolation=cv2.INTER_NEAREST) * scale_back
            return disp_full
        return disp_small

    def colorize_disparity(self, disp_px: np.ndarray) -> np.ndarray:
        clipped = np.clip(disp_px, 0.0, float(self.num_disparities))
        norm = (clipped / float(self.num_disparities) * 255.0).astype(np.uint8)
        colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        colored[disp_px <= 0.5] = (18, 18, 22)
        return colored

    def _epipolar_template_disparity(
        self,
        rect_left_gray: np.ndarray,
        rect_right_gray: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Optional[float]:
        """Mencocokkan patch objek sepanjang pita horizontal epipolar untuk permukaan minim tekstur."""
        H, W = rect_left_gray.shape[:2]
        x, y, w, h = bbox
        # Gunakan bagian tengah 75% bbox agar latar belakang di pinggir objek tidak mendominasi korelasi.
        px0 = max(0, x + int(0.12 * w))
        py0 = max(0, y + int(0.12 * h))
        px1 = min(W, x + int(0.88 * w))
        py1 = min(H, y + int(0.88 * h))
        pw, ph = px1 - px0, py1 - py0
        if pw < 10 or ph < 10:
            return None

        tpl = rect_left_gray[py0:py1, px0:px1]
        sx0 = max(0, px0 - self.num_disparities)
        sx1 = min(W, px1 + 4)
        sy0 = max(0, py0 - 2)
        sy1 = min(H, py1 + 2)
        if (sx1 - sx0) <= pw or (sy1 - sy0) < ph:
            return None

        strip = rect_right_gray[sy0:sy1, sx0:sx1]
        res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < 0.55:
            return None

        best_x = max_loc[0]
        best_y = max_loc[1]
        # Interpolasi parabolik sub-piksel di sekitar puncak korelasi horizontal.
        sub_offset = 0.0
        if 0 < best_x < res.shape[1] - 1:
            c_left = float(res[best_y, best_x - 1])
            c_mid = float(res[best_y, best_x])
            c_right = float(res[best_y, best_x + 1])
            denom = 2.0 * (c_left - 2.0 * c_mid + c_right)
            if abs(denom) > 1e-6:
                sub_offset = float(np.clip((c_left - c_right) / denom, -0.5, 0.5))

        matched_x_right = sx0 + best_x + sub_offset
        disp = float(px0) - matched_x_right
        return disp if disp > 1.0 else None

    def _trim_rows_by_depth(
        self,
        mask: np.ndarray,
        disp_px: np.ndarray,
        bbox: Tuple[int, int, int, int],
        d_body: float,
    ) -> Tuple[int, int]:
        """Memangkas baris ujung (mis. pantulan lantai di bawah kaki) yang kedalamannya jauh dari badan."""
        _, y, _, h = bbox
        y_start = max(0, y)
        y_end = min(mask.shape[0], y + h)
        ok_rows = []
        for r in range(y_start, y_end):
            mr = mask[r] > 0
            cnt = int(np.count_nonzero(mr))
            if cnt == 0:
                continue
            dv = disp_px[r][mr]
            dv = dv[dv > self.min_valid_disp]
            if float(dv.size) >= max(3.0, 0.3 * float(cnt)) and abs(float(np.median(dv)) - d_body) <= 0.10 * d_body:
                ok_rows.append(r)
        if not ok_rows:
            return y, y + h - 1
        return ok_rows[0], ok_rows[-1]

    def measure_entity(
        self,
        entity: TrackedEntity,
        disp_px: np.ndarray,
        rect_left_gray: np.ndarray,
        rect_right_gray: np.ndarray,
    ) -> Optional[Measurement3D]:
        x, y, w, h = entity.bbox
        H_img = disp_px.shape[0]
        f_px = self.calib.focal_px
        B_cm = self.calib.baseline_cm
        cx0, cy0 = self.calib.principal_point
        tall = entity.mask is not None and h >= 1.8 * w and not entity.label.startswith("OBJEK")

        valid_disps = np.array([], dtype=np.float32)
        if entity.mask is not None:
            inner_mask = cv2.erode(entity.mask, self._erode_kern, iterations=1)
            if np.count_nonzero(inner_mask) < 25:
                inner_mask = entity.mask
            roi_d = disp_px[inner_mask > 0]
            valid_disps = roi_d[(roi_d > self.min_valid_disp) & (roi_d < self.num_disparities - 1)]
            if tall:
                # Kedalaman badan diambil dari torso agar piksel lantai/latar di sela kaki tidak membuat Z terlalu jauh.
                band = np.zeros_like(inner_mask)
                y0 = max(0, y + int(0.15 * h))
                y1 = min(H_img, y + int(0.55 * h))
                band[y0:y1] = inner_mask[y0:y1]
                band_d = disp_px[band > 0]
                band_valid = band_d[(band_d > self.min_valid_disp) & (band_d < self.num_disparities - 1)]
                if band_valid.size >= 30:
                    valid_disps = band_valid
        else:
            roi_d = disp_px[y : y + h, x : x + w]
            valid_disps = roi_d[(roi_d > self.min_valid_disp) & (roi_d < self.num_disparities - 1)]

        tpl_disp: Optional[float] = None
        if not (tall and valid_disps.size >= 120):
            tpl_disp = self._epipolar_template_disparity(rect_left_gray, rect_right_gray, entity.bbox)
            if tpl_disp is not None and tpl_disp <= self.min_valid_disp:
                tpl_disp = None

        d_final: Optional[float] = None
        depth_span_cm = 0.0
        if valid_disps.size >= 30:
            p20, p50, p80 = np.percentile(valid_disps, [20, 50, 80])
            d_sgbm = float(p50)
            if tall and valid_disps.size >= 120:
                d_final = d_sgbm
            elif tpl_disp is not None and abs(d_sgbm - tpl_disp) <= 3.5:
                d_final = 0.65 * d_sgbm + 0.35 * tpl_disp
            elif tpl_disp is not None and valid_disps.size < 120:
                d_final = tpl_disp
            else:
                d_final = d_sgbm

            if p20 > self.min_valid_disp and p80 > self.min_valid_disp:
                z_near = (f_px * B_cm) / float(p80)
                z_far = (f_px * B_cm) / float(p20)
                depth_span_cm = max(0.0, float(z_far - z_near))
        elif tpl_disp is not None:
            d_final = tpl_disp

        if d_final is None or d_final < self.min_valid_disp:
            return None

        z_cm = (f_px * B_cm) / d_final
        if tall and entity.mask is not None and entity.source != "manual":
            top, bot = self._trim_rows_by_depth(entity.mask, disp_px, entity.bbox, d_final)
            h_eff = max(1, bot - top + 1)
            out_bbox = (x, top, w, h_eff)
        else:
            out_bbox = entity.bbox
            h_eff = h

        u_c, v_c = entity.centroid_px
        x_cm = ((u_c - cx0) * z_cm) / f_px
        y_cm = ((v_c - cy0) * z_cm) / f_px
        width_cm = (float(w) * z_cm) / f_px
        height_cm = (float(h_eff) * z_cm) / f_px
        # Tinggi dianggap terpotong bila kotak asli menyentuh tepi gambar, termasuk pantulan lantai di tepi bawah.
        truncated = (y <= 2) or (y + h >= H_img - 3) or (out_bbox[1] <= 2)

        return Measurement3D(
            label=entity.label,
            bbox=out_bbox,
            centroid_px=entity.centroid_px,
            disparity_px=d_final,
            distance_z_cm=z_cm,
            width_cm=width_cm,
            height_cm=height_cm,
            depth_span_cm=depth_span_cm,
            xyz_cm=(x_cm, y_cm, z_cm),
            truncated=truncated,
        )

    def point_to_3d(self, u: int, v: int, disp_px: np.ndarray, patch: int = 5) -> Optional[Tuple[float, float, float]]:
        H, W = disp_px.shape[:2]
        x0, x1 = max(0, u - patch), min(W, u + patch + 1)
        y0, y1 = max(0, v - patch), min(H, v + patch + 1)
        sub = disp_px[y0:y1, x0:x1]
        valid = sub[sub > self.min_valid_disp]
        if valid.size == 0:
            return None
        d = float(np.median(valid))
        f_px = self.calib.focal_px
        z_cm = (f_px * self.calib.baseline_cm) / d
        cx0, cy0 = self.calib.principal_point
        x_cm = ((float(u) - cx0) * z_cm) / f_px
        y_cm = ((float(v) - cy0) * z_cm) / f_px
        return (x_cm, y_cm, z_cm)

    @staticmethod
    def euclidean_distance_cm(a: Measurement3D, b: Measurement3D) -> float:
        pa = np.array(a.xyz_cm, dtype=np.float64)
        pb = np.array(b.xyz_cm, dtype=np.float64)
        return float(np.linalg.norm(pa - pb))
