import json
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

CAMERA_ORDER_PATH = Path("data/camera_order.json")


def load_camera_order(path: Path = CAMERA_ORDER_PATH) -> Optional[Tuple[int, int]]:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        left = int(raw["left"])
        right = int(raw["right"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return left, right


def save_camera_order(left: int, right: int, path: Path = CAMERA_ORDER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"left": int(left), "right": int(right)}, indent=2),
        encoding="utf-8",
    )


def resolve_stereo_indices(left_arg: Optional[str], right_arg: Optional[str]) -> Tuple[str, str]:
    saved = load_camera_order()
    default_l = str(saved[0]) if saved is not None else "1"
    default_r = str(saved[1]) if saved is not None else "2"
    left = str(left_arg) if left_arg is not None else default_l
    right = str(right_arg) if right_arg is not None else default_r
    return left, right


def rectified_match_stats(
    engine, raw_l: np.ndarray, raw_r: np.ndarray, top_n: int = 60
) -> Tuple[float, int]:
    rect_l, rect_r = engine.rectify_pair(raw_l, raw_r)
    gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=1500)
    kp_l, des_l = orb.detectAndCompute(gray_l, None)
    kp_r, des_r = orb.detectAndCompute(gray_r, None)
    if des_l is None or des_r is None:
        return float("inf"), 0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(des_l, des_r), key=lambda m: m.distance)[:top_n]
    if len(matches) < 10:
        return float("inf"), 0

    abs_dys: List[float] = []
    pos = 0
    max_disp = float(engine.num_disparities)
    for m in matches:
        xl, yl = kp_l[m.queryIdx].pt
        xr, yr = kp_r[m.trainIdx].pt
        dy = abs(yl - yr)
        dx = xl - xr
        abs_dys.append(dy)
        if dy <= 3.0 and 0.5 <= dx <= max_disp:
            pos += 1
    return float(np.median(abs_dys)), pos


def ensure_camera_order(stream, engine, warmup_frames: int = 24) -> Tuple[bool, float]:
    dy_ab_list: List[float] = []
    dy_ba_list: List[float] = []
    pos_ab = 0
    pos_ba = 0

    for idx in range(1, warmup_frames + 1):
        ok, raw_l, raw_r = stream.read()
        if not ok or raw_l is None or raw_r is None:
            continue
        if idx in (12, 18, 24):
            d_ab, p_ab = rectified_match_stats(engine, raw_l, raw_r)
            d_ba, p_ba = rectified_match_stats(engine, raw_r, raw_l)
            dy_ab_list.append(d_ab)
            dy_ba_list.append(d_ba)
            pos_ab += p_ab
            pos_ba += p_ba

    dy_ab_valid = [v for v in dy_ab_list if np.isfinite(v)]
    dy_ba_valid = [v for v in dy_ba_list if np.isfinite(v)]
    dy_ab = float(np.median(dy_ab_valid)) if dy_ab_valid else float("inf")
    dy_ba = float(np.median(dy_ba_valid)) if dy_ba_valid else float("inf")

    if (
        np.isfinite(dy_ab)
        and np.isfinite(dy_ba)
        and abs(dy_ab - dy_ba) >= 2.0
        and min(dy_ab, dy_ba) < 0.7 * max(dy_ab, dy_ba)
    ):
        swapped = dy_ba < dy_ab
    else:
        swapped = pos_ba > 1.5 * max(pos_ab, 5)

    best_dy = dy_ba if swapped else dy_ab
    if swapped:
        stream.swap()
        print(
            f"[INFO] Urutan kamera tertukar, otomatis ditukar: "
            f"kiri={stream.left_src}, kanan={stream.right_src} (dy {dy_ab:.1f} vs {dy_ba:.1f} px)"
        )
    else:
        print(
            f"[OK] Urutan kamera benar: "
            f"kiri={stream.left_src}, kanan={stream.right_src} (dy {dy_ab:.1f} vs {dy_ba:.1f} px)"
        )

    if best_dy > 3.0:
        print(
            f"[PERINGATAN] Posisi kamera berubah sejak kalibrasi (selisih vertikal {best_dy:.1f} px). "
            "Lakukan kalibrasi ulang agar jarak akurat."
        )

    if isinstance(stream.left_src, int) and isinstance(stream.right_src, int):
        save_camera_order(stream.left_src, stream.right_src)
    return swapped, best_dy
