import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


@dataclass
class StereoCalibrationData:
    image_size: Tuple[int, int]
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    E: np.ndarray
    F: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    map1x: np.ndarray
    map1y: np.ndarray
    map2x: np.ndarray
    map2y: np.ndarray
    rms_left: float
    rms_right: float
    rms_stereo: float
    square_size_cm: float

    @property
    def focal_px(self) -> float:
        return float(self.P1[0, 0])

    @property
    def baseline_cm(self) -> float:
        # P2[0, 3] stores -f * Tx in rectified coordinates; fallback to ||T|| if zero.
        tx_from_p2 = abs(float(self.P2[0, 3])) / max(self.focal_px, 1e-6)
        if tx_from_p2 > 1e-4:
            return tx_from_p2
        return float(np.linalg.norm(self.T))

    @property
    def principal_point(self) -> Tuple[float, float]:
        return float(self.P1[0, 2]), float(self.P1[1, 2])


def save_stereo_calibration(
    npz_path: Path,
    image_size: Tuple[int, int],
    K1: np.ndarray,
    D1: np.ndarray,
    K2: np.ndarray,
    D2: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
    F: np.ndarray,
    R1: np.ndarray,
    R2: np.ndarray,
    P1: np.ndarray,
    P2: np.ndarray,
    Q: np.ndarray,
    rms_left: float,
    rms_right: float,
    rms_stereo: float,
    square_size_cm: float,
) -> StereoCalibrationData:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    map1x, map1y = cv2.initUndistortRectifyMap(
        K1, D1, R1, P1, image_size, cv2.CV_32FC1
    )
    map2x, map2y = cv2.initUndistortRectifyMap(
        K2, D2, R2, P2, image_size, cv2.CV_32FC1
    )

    np.savez_compressed(
        npz_path,
        image_size=np.array(image_size, dtype=np.int32),
        K1=K1,
        D1=D1,
        K2=K2,
        D2=D2,
        R=R,
        T=T,
        E=E,
        F=F,
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
        rms_left=np.float64(rms_left),
        rms_right=np.float64(rms_right),
        rms_stereo=np.float64(rms_stereo),
        square_size_cm=np.float64(square_size_cm),
    )

    calib = StereoCalibrationData(
        image_size=image_size,
        K1=K1,
        D1=D1,
        K2=K2,
        D2=D2,
        R=R,
        T=T,
        E=E,
        F=F,
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
        map1x=map1x,
        map1y=map1y,
        map2x=map2x,
        map2y=map2y,
        rms_left=rms_left,
        rms_right=rms_right,
        rms_stereo=rms_stereo,
        square_size_cm=square_size_cm,
    )

    summary = {
        "image_width": int(image_size[0]),
        "image_height": int(image_size[1]),
        "focal_px_rectified": round(calib.focal_px, 3),
        "baseline_cm": round(calib.baseline_cm, 4),
        "principal_point_px": [round(calib.principal_point[0], 2), round(calib.principal_point[1], 2)],
        "rms_left_px": round(float(rms_left), 4),
        "rms_right_px": round(float(rms_right), 4),
        "rms_stereo_px": round(float(rms_stereo), 4),
        "square_size_cm": round(float(square_size_cm), 3),
        "translation_vector_cm": [round(float(v), 4) for v in T.ravel()],
    }
    summary_path = npz_path.with_name(f"{npz_path.stem}_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return calib


def load_stereo_calibration(npz_path: Path) -> StereoCalibrationData:
    if not npz_path.exists():
        raise FileNotFoundError(
            f"File kalibrasi tidak ditemukan di {npz_path}. Jalankan 0_stereo_calibration.py terlebih dahulu."
        )
    raw = np.load(npz_path)
    img_size_arr = raw["image_size"]
    image_size = (int(img_size_arr[0]), int(img_size_arr[1]))
    K1 = raw["K1"]
    D1 = raw["D1"]
    K2 = raw["K2"]
    D2 = raw["D2"]
    R = raw["R"]
    T = raw["T"]
    E = raw["E"]
    F = raw["F"]
    R1 = raw["R1"]
    R2 = raw["R2"]
    P1 = raw["P1"]
    P2 = raw["P2"]
    Q = raw["Q"]

    map1x, map1y = cv2.initUndistortRectifyMap(
        K1, D1, R1, P1, image_size, cv2.CV_32FC1
    )
    map2x, map2y = cv2.initUndistortRectifyMap(
        K2, D2, R2, P2, image_size, cv2.CV_32FC1
    )

    return StereoCalibrationData(
        image_size=image_size,
        K1=K1,
        D1=D1,
        K2=K2,
        D2=D2,
        R=R,
        T=T,
        E=E,
        F=F,
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
        map1x=map1x,
        map1y=map1y,
        map2x=map2x,
        map2y=map2y,
        rms_left=float(raw["rms_left"]),
        rms_right=float(raw["rms_right"]),
        rms_stereo=float(raw["rms_stereo"]),
        square_size_cm=float(raw["square_size_cm"]),
    )
