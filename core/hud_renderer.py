from typing import List, Optional, Tuple

import cv2
import numpy as np

from core.stereo_depth import Measurement3D


def draw_label_box(
    canvas: np.ndarray,
    lines: List[str],
    origin: Tuple[int, int],
    accent_bgr: Tuple[int, int, int],
    font_scale: float = 0.48,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    line_h = int(20 * (font_scale / 0.48))
    pad = 6
    max_w = 0
    for txt in lines:
        (tw, _), _ = cv2.getTextSize(txt, font, font_scale, 1)
        max_w = max(max_w, tw)

    H, W = canvas.shape[:2]
    box_w = max_w + 2 * pad
    box_h = len(lines) * line_h + pad + 4
    x0 = int(np.clip(origin[0], 4, max(4, W - box_w - 4)))
    y0 = int(np.clip(origin[1], 44, max(44, H - box_h - 4)))

    roi = canvas[y0 : y0 + box_h, x0 : x0 + box_w]
    dark = np.full_like(roi, (20, 22, 26))
    cv2.addWeighted(dark, 0.78, roi, 0.22, 0.0, roi)
    cv2.rectangle(canvas, (x0, y0), (x0 + box_w, y0 + box_h), accent_bgr, 1)

    for idx, txt in enumerate(lines):
        ty = y0 + (idx + 1) * line_h - 2
        cv2.putText(canvas, txt, (x0 + pad, ty), font, font_scale, (242, 245, 248), 1, cv2.LINE_AA)


def draw_entity_measurement(
    canvas: np.ndarray,
    meas: Measurement3D,
    color_bgr: Tuple[int, int, int],
    is_stereo: bool = True,
) -> None:
    x, y, w, h = meas.bbox
    cv2.rectangle(canvas, (x, y), (x + w, y + h), color_bgr, 2)
    cx, cy = int(round(meas.centroid_px[0])), int(round(meas.centroid_px[1]))
    cv2.circle(canvas, (cx, cy), 4, color_bgr, -1, cv2.LINE_AA)

    height_txt = (
        f">{meas.height_cm:.1f} cm (terpotong)" if getattr(meas, "truncated", False) else f"{meas.height_cm:.1f} cm"
    )
    lines = [
        f"{meas.label} | Jarak Z: {meas.distance_z_cm:.1f} cm",
        f"Lebar/Panjang: {meas.width_cm:.1f} cm | Tinggi: {height_txt}",
    ]
    if is_stereo and meas.depth_span_cm > 0.2:
        lines.append(f"Disp: {meas.disparity_px:.1f} px | Rentang Tebal: {meas.depth_span_cm:.1f} cm")
    elif not is_stereo:
        lines.append("Mode: Asumsi Ukuran Referensi (Monokular)")

    box_h = len(lines) * 20 + 12
    if "OBJEK" in meas.label and (y + h + box_h + 10) < canvas.shape[0]:
        # Letakkan label objek di bawah kotaknya agar tidak menumpuk di atas label mahasiswa.
        label_y = y + h + 8
    else:
        label_y = y - box_h
        if label_y < 46:
            label_y = y + 6
    draw_label_box(canvas, lines, (x, label_y), color_bgr)


def draw_pair_distance(
    canvas: np.ndarray,
    person_meas: Optional[Measurement3D],
    obj_meas: Optional[Measurement3D],
    dist_3d_cm: Optional[float],
) -> None:
    if person_meas is None or obj_meas is None or dist_3d_cm is None:
        return
    p1 = (int(round(person_meas.centroid_px[0])), int(round(person_meas.centroid_px[1])))
    p2 = (int(round(obj_meas.centroid_px[0])), int(round(obj_meas.centroid_px[1])))
    cv2.line(canvas, p1, p2, (55, 225, 255), 2, cv2.LINE_AA)
    mid_x = max(8, (p1[0] + p2[0]) // 2 - 85)
    mid_y = (p1[1] + p2[1]) // 2 + 12
    _, oy, _, oh = obj_meas.bbox
    if oy + oh <= mid_y + 28 and mid_y < oy + oh + 84:
        mid_y = min(canvas.shape[0] - 36, oy + oh + 84)
    dz = abs(person_meas.distance_z_cm - obj_meas.distance_z_cm)
    draw_label_box(
        canvas,
        [f"Jarak Objek ke Mhs: {dist_3d_cm:.1f} cm (dZ: {dz:.1f} cm)"],
        (mid_x, mid_y),
        (55, 225, 255),
    )


def draw_top_bar(
    canvas: np.ndarray,
    title: str,
    fps: float,
    frame_ms: float,
    extra_info: str = "",
) -> None:
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 40), (18, 20, 24), -1)
    cv2.line(canvas, (0, 40), (canvas.shape[1], 40), (70, 75, 85), 1)

    fps_badge = f"FPS: {fps:5.1f} ({frame_ms:4.1f} ms)"
    cv2.rectangle(canvas, (8, 6), (222, 34), (32, 95, 48), -1)
    cv2.rectangle(canvas, (8, 6), (222, 34), (80, 235, 120), 1)
    cv2.putText(
        canvas,
        fps_badge,
        (16, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (235, 255, 240),
        2,
        cv2.LINE_AA,
    )

    header = f"{title} | {extra_info}" if extra_info else title
    cv2.putText(
        canvas,
        header,
        (234, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (225, 230, 238),
        1,
        cv2.LINE_AA,
    )


def draw_ruler_segment(
    canvas: np.ndarray,
    pts_px: List[Tuple[int, int]],
    pts_3d: List[Optional[Tuple[float, float, float]]],
) -> None:
    for idx, pt in enumerate(pts_px):
        cv2.circle(canvas, pt, 5, (80, 80, 255), -1, cv2.LINE_AA)
        if idx < len(pts_3d) and pts_3d[idx] is not None:
            z_val = pts_3d[idx][2]
            cv2.putText(
                canvas,
                f"P{idx+1}(Z={z_val:.1f}cm)",
                (pt[0] + 7, pt[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (120, 180, 255),
                1,
                cv2.LINE_AA,
            )

    if len(pts_px) == 2:
        cv2.line(canvas, pts_px[0], pts_px[1], (90, 90, 255), 2, cv2.LINE_AA)
        if len(pts_3d) == 2 and pts_3d[0] is not None and pts_3d[1] is not None:
            seg_len = float(np.linalg.norm(np.array(pts_3d[0]) - np.array(pts_3d[1])))
            mx = (pts_px[0][0] + pts_px[1][0]) // 2 - 65
            my = (pts_px[0][1] + pts_px[1][1]) // 2 - 26
            draw_label_box(canvas, [f"Mistar 3D P1-P2: {seg_len:.2f} cm"], (mx, my), (90, 90, 255))
