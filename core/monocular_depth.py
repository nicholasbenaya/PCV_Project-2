from typing import Optional, Tuple

import cv2
import numpy as np

from core.calibration_io import StereoCalibrationData
from core.detector import TrackedEntity
from core.stereo_depth import Measurement3D


class MonocularDepthEstimator:
    """Estimator jarak dan dimensi kamera tunggal berbasis kemiripan segitiga (Triangle Similarity)."""

    def __init__(
        self,
        calib: StereoCalibrationData,
        ref_object_width_cm: float = 18.0,
        ref_person_height_cm: float = 82.0,
    ) -> None:
        self.image_size = calib.image_size
        self.K = calib.K1
        self.D = calib.D1
        self.new_K, _ = cv2.getOptimalNewCameraMatrix(
            self.K, self.D, self.image_size, alpha=0.0, newImgSize=self.image_size
        )
        self.map_x, self.map_y = cv2.initUndistortRectifyMap(
            self.K, self.D, None, self.new_K, self.image_size, cv2.CV_32FC1
        )
        self.fx = float(self.new_K[0, 0])
        self.fy = float(self.new_K[1, 1])
        self.cx = float(self.new_K[0, 2])
        self.cy = float(self.new_K[1, 2])
        self.ref_object_width_cm = ref_object_width_cm
        self.ref_person_height_cm = ref_person_height_cm

    def undistort(self, raw_frame: np.ndarray) -> np.ndarray:
        return cv2.remap(raw_frame, self.map_x, self.map_y, cv2.INTER_LINEAR)

    def measure_object(self, entity: TrackedEntity) -> Optional[Measurement3D]:
        x, y, w, h = entity.bbox
        if w < 6 or h < 6:
            return None
        # Kamera tunggal tidak punya disparitas; kedalaman ditebak murni dari asumsi lebar referensi W_ref.
        z_cm = (self.fx * self.ref_object_width_cm) / float(w)
        u_c, v_c = entity.centroid_px
        x_cm = ((u_c - self.cx) * z_cm) / self.fx
        y_cm = ((v_c - self.cy) * z_cm) / self.fy
        width_cm = (float(w) * z_cm) / self.fx
        height_cm = (float(h) * z_cm) / self.fy

        return Measurement3D(
            label=entity.label,
            bbox=entity.bbox,
            centroid_px=entity.centroid_px,
            disparity_px=0.0,
            distance_z_cm=z_cm,
            width_cm=width_cm,
            height_cm=height_cm,
            depth_span_cm=0.0,
            xyz_cm=(x_cm, y_cm, z_cm),
        )

    def measure_person(self, entity: TrackedEntity) -> Optional[Measurement3D]:
        x, y, w, h = entity.bbox
        if w < 10 or h < 10:
            return None
        z_cm = (self.fy * self.ref_person_height_cm) / float(h)
        u_c, v_c = entity.centroid_px
        x_cm = ((u_c - self.cx) * z_cm) / self.fx
        y_cm = ((v_c - self.cy) * z_cm) / self.fy
        width_cm = (float(w) * z_cm) / self.fx
        height_cm = (float(h) * z_cm) / self.fy

        return Measurement3D(
            label=entity.label,
            bbox=entity.bbox,
            centroid_px=entity.centroid_px,
            disparity_px=0.0,
            distance_z_cm=z_cm,
            width_cm=width_cm,
            height_cm=height_cm,
            depth_span_cm=0.0,
            xyz_cm=(x_cm, y_cm, z_cm),
        )

    @staticmethod
    def euclidean_distance_cm(a: Measurement3D, b: Measurement3D) -> float:
        pa = np.array(a.xyz_cm, dtype=np.float64)
        pb = np.array(b.xyz_cm, dtype=np.float64)
        return float(np.linalg.norm(pa - pb))
