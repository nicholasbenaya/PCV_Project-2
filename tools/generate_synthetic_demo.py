import argparse
import json
import math
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def make_forward_distortion_maps(
    K: np.ndarray, D: np.ndarray, width: int, height: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Membuat peta remap yang menambahkan distorsi lensa realistis pada citra pinhole ideal."""
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    pts = np.stack([u.ravel(), v.ravel()], axis=-1).reshape(-1, 1, 2)
    # undistortPoints mengembalikan koordinat ternormalisasi ideal (x, y) untuk piksel terdistorsi (u, v).
    norm_ideal = cv2.undistortPoints(pts, K, D)
    xy = norm_ideal.reshape(height, width, 2)
    map_x = (K[0, 0] * xy[:, :, 0] + K[0, 2]).astype(np.float32)
    map_y = (K[1, 1] * xy[:, :, 1] + K[1, 2]).astype(np.float32)
    return map_x, map_y


def make_textured_pattern(width: int, height: int, base_bgr: Tuple[int, int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:] = base_bgr
    noise_small = rng.integers(-28, 29, size=(max(height // 4, 4), max(width // 4, 4), 3), dtype=np.int16)
    noise_up = cv2.resize(noise_small.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    mixed = np.clip(canvas.astype(np.float32) + noise_up, 0, 255).astype(np.uint8)
    return mixed


def warp_planar_quad(
    canvas: np.ndarray,
    texture: np.ndarray,
    corners_3d: np.ndarray,
    K: np.ndarray,
    R_cam: np.ndarray,
    t_cam: np.ndarray,
) -> np.ndarray:
    """Memproyeksikan bidang 3D bertekstur ke kanvas kamera pinhole ideal."""
    pts_cam = (R_cam @ corners_3d.T).T + t_cam.reshape(1, 3)
    if np.any(pts_cam[:, 2] <= 10.0):
        return canvas
    uv = (K @ pts_cam.T).T
    dst_pts = (uv[:, :2] / uv[:, 2:3]).astype(np.float32)

    th, tw = texture.shape[:2]
    src_pts = np.array(
        [[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(
        texture,
        H,
        (canvas.shape[1], canvas.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    mask = np.zeros((canvas.shape[0], canvas.shape[1]), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(dst_pts).astype(np.int32), 255, lineType=cv2.LINE_AA)
    out = canvas.copy()
    out[mask > 0] = warped[mask > 0]
    return out


def build_board_texture(inner_cols: int, inner_rows: int, sq_px: int = 80, margin_sq: float = 0.6) -> Tuple[np.ndarray, float, float]:
    cols = inner_cols + 1
    rows = inner_rows + 1
    pad = int(round(sq_px * margin_sq))
    w = cols * sq_px + 2 * pad
    h = rows * sq_px + 2 * pad
    tex = np.full((h, w, 3), 245, dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                x0 = pad + c * sq_px
                y0 = pad + r * sq_px
                tex[y0 : y0 + sq_px, x0 : x0 + sq_px] = (18, 18, 18)
    total_w_squares = cols + 2.0 * margin_sq
    total_h_squares = rows + 2.0 * margin_sq
    return tex, total_w_squares, total_h_squares


def build_student_texture() -> np.ndarray:
    """Membuat tekstur siluet mahasiswa (kepala/tangan warna kulit YCrCb + baju bertekstur)."""
    w, h = 220, 410
    tex = np.zeros((h, w, 3), dtype=np.uint8)
    # Warna latar transparan ditandai hitam murni lalu dimasking lewat siluet; di sini kita isi panel papan peraga/tubuh.
    shirt = make_textured_pattern(w, h, (118, 76, 52), seed=42)
    tex[:] = shirt

    # Kerah dan garis kemeja supaya StereoSGBM mendapat gradien tekstur yang kaya pada tubuh mahasiswa.
    for y in range(135, h, 24):
        cv2.line(tex, (12, y), (w - 12, y), (92, 58, 38), 2)
    for x in range(20, w, 28):
        cv2.line(tex, (x, 135), (x, h - 10), (135, 92, 66), 1)

    # Area latar di kiri-kanan kepala dibuat kontras netral terang seperti kartu ID/bahu atas, kepala warna kulit YCrCb valid.
    tex[:135, :] = make_textured_pattern(w, 135, (145, 95, 65), seed=7)
    skin_bgr = (132, 168, 218)  # Cr ~ 154, Cb ~ 106 (masuk rentang kulit manusia YCrCb).
    cv2.ellipse(tex, (w // 2, 62), (46, 54), 0, 0, 360, skin_bgr, -1, cv2.LINE_AA)
    cv2.rectangle(tex, (w // 2 - 18, 105), (w // 2 + 18, 142), skin_bgr, -1)
    # Rambut, mata, dan mulut agar fitur wajah natural.
    cv2.ellipse(tex, (w // 2, 34), (47, 24), 0, 180, 360, (35, 32, 30), -1, cv2.LINE_AA)
    cv2.circle(tex, (w // 2 - 16, 58), 5, (35, 35, 35), -1)
    cv2.circle(tex, (w // 2 + 16, 58), 5, (35, 35, 35), -1)
    cv2.ellipse(tex, (w // 2, 82), (14, 6), 0, 0, 180, (95, 95, 165), 2)

    # Tangan kiri & kanan di sisi tubuh dengan warna kulit yang sama.
    cv2.ellipse(tex, (26, 265), (20, 28), 0, 0, 360, skin_bgr, -1, cv2.LINE_AA)
    cv2.ellipse(tex, (w - 26, 265), (20, 28), 0, 0, 360, skin_bgr, -1, cv2.LINE_AA)
    cv2.putText(tex, "MHS", (w // 2 - 34, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (235, 235, 235), 2, cv2.LINE_AA)
    return tex


def build_object_texture() -> np.ndarray:
    """Membuat tekstur kotak objek berwarna hijau-sian cerah (mudah disegmentasi HSV & kaya tekstur stereo)."""
    w, h = 240, 320
    tex = make_textured_pattern(w, h, (65, 185, 45), seed=99)
    cv2.rectangle(tex, (8, 8), (w - 9, h - 9), (30, 115, 25), 5)
    for y in range(32, h - 20, 36):
        cv2.line(tex, (18, y), (w - 18, y), (45, 140, 30), 2)
    for x in range(30, w - 20, 40):
        cv2.line(tex, (x, 20), (x, h - 20), (85, 215, 65), 2)
    cv2.rectangle(tex, (36, 110), (w - 36, 205), (45, 155, 35), -1)
    cv2.putText(tex, "OBJEK", (46, 152), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (240, 250, 240), 2, cv2.LINE_AA)
    cv2.putText(tex, "24x32cm", (48, 188), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (230, 245, 230), 2, cv2.LINE_AA)
    return tex


def generate_synthetic_dataset(out_dir: Path, inner_cols: int = 9, inner_rows: int = 6, square_cm: float = 2.5) -> None:
    width, height = 640, 480
    calib_l_dir = out_dir / "calib_left"
    calib_r_dir = out_dir / "calib_right"
    calib_l_dir.mkdir(parents=True, exist_ok=True)
    calib_r_dir.mkdir(parents=True, exist_ok=True)

    # Parameter intrinsik dan ekstrinsik ground-truth kamera stereo (Baseline ~ 12.0 cm).
    K1 = np.array([[620.0, 0.0, 320.0], [0.0, 620.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D1 = np.array([-0.075, 0.018, 0.0004, -0.0003, 0.0], dtype=np.float64)

    K2 = np.array([[621.5, 0.0, 318.5], [0.0, 621.5, 241.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D2 = np.array([-0.070, 0.015, -0.0003, 0.0004, 0.0], dtype=np.float64)

    R_stereo, _ = cv2.Rodrigues(np.array([0.006, -0.012, 0.004], dtype=np.float64))
    T_stereo = np.array([-12.0, 0.06, 0.08], dtype=np.float64)  # Kamera kanan bergeser +12 cm di sumbu X dunia.

    dist_map1x, dist_map1y = make_forward_distortion_maps(K1, D1, width, height)
    dist_map2x, dist_map2y = make_forward_distortion_maps(K2, D2, width, height)

    wall_tex = make_textured_pattern(1200, 900, (198, 202, 206), seed=123)
    for gx in range(0, 1200, 120):
        cv2.line(wall_tex, (gx, 0), (gx, 900), (182, 186, 190), 1)
    for gy in range(0, 900, 90):
        cv2.line(wall_tex, (0, gy), (1200, gy), (182, 186, 190), 1)

    wall_corners_3d = np.array(
        [[-185.0, -140.0, 270.0], [195.0, -140.0, 270.0], [195.0, 140.0, 270.0], [-185.0, 140.0, 270.0]],
        dtype=np.float64,
    )

    def render_scene_pair(quads: list[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        base_l = np.full((height, width, 3), 195, dtype=np.uint8)
        base_r = np.full((height, width, 3), 195, dtype=np.uint8)

        I_rot = np.eye(3, dtype=np.float64)
        zero_t = np.zeros(3, dtype=np.float64)

        # Urutkan dari Z terjauh ke terdekat (painter's algorithm).
        all_quads = [(wall_tex, wall_corners_3d)] + quads
        all_quads.sort(key=lambda item: float(np.mean(item[1][:, 2])), reverse=True)

        for tex, c3d in all_quads:
            base_l = warp_planar_quad(base_l, tex, c3d, K1, I_rot, zero_t)
            base_r = warp_planar_quad(base_r, tex, c3d, K2, R_stereo, T_stereo)

        dist_l = cv2.remap(base_l, dist_map1x, dist_map1y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dist_r = cv2.remap(base_r, dist_map2x, dist_map2y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return dist_l, dist_r

    board_tex, tot_w_sq, tot_h_sq = build_board_texture(inner_cols, inner_rows, sq_px=80, margin_sq=0.6)
    half_bw = 0.5 * tot_w_sq * square_cm
    half_bh = 0.5 * tot_h_sq * square_cm
    local_board = np.array(
        [[-half_bw, -half_bh, 0.0], [half_bw, -half_bh, 0.0], [half_bw, half_bh, 0.0], [-half_bw, half_bh, 0.0]],
        dtype=np.float64,
    )

    poses = [
        (2.0, 0.0, 82.0, 0.08, -0.06, 0.02),
        (-6.0, -5.0, 86.0, 0.46, 0.36, -0.08),
        (12.0, -5.0, 88.0, -0.44, -0.38, 0.06),
        (-7.0, 6.0, 92.0, -0.48, 0.34, 0.10),
        (11.0, 7.0, 94.0, 0.42, -0.40, -0.09),
        (4.0, 0.0, 76.0, -0.35, 0.52, 0.04),
        (8.0, -3.0, 78.0, 0.50, -0.36, -0.05),
        (-4.0, 4.0, 104.0, 0.52, 0.42, 0.12),
        (10.0, -4.0, 106.0, -0.50, -0.44, -0.11),
        (3.0, 6.0, 82.0, 0.56, 0.08, -0.15),
        (6.0, -6.0, 84.0, -0.54, -0.08, 0.14),
        (-8.0, 1.0, 96.0, 0.12, 0.58, -0.06),
        (14.0, 1.0, 98.0, -0.12, -0.56, 0.07),
        (-2.0, -2.0, 112.0, 0.38, -0.46, 0.18),
        (9.0, 4.0, 114.0, -0.42, 0.44, -0.16),
        (5.0, 2.0, 80.0, 0.36, 0.36, 0.22),
        (7.0, -2.0, 88.0, -0.34, 0.50, -0.20),
        (-4.0, 5.0, 98.0, 0.48, -0.32, 0.05),
    ]

    for idx, (tx, ty, tz, rx, ry, rz) in enumerate(poses):
        R_b, _ = cv2.Rodrigues(np.array([rx, ry, rz], dtype=np.float64))
        c3d = (R_b @ local_board.T).T + np.array([[tx, ty, tz]], dtype=np.float64)
        img_l, img_r = render_scene_pair([(board_tex, c3d)])
        cv2.imwrite(str(calib_l_dir / f"pair_{idx:02d}.png"), img_l)
        cv2.imwrite(str(calib_r_dir / f"pair_{idx:02d}.png"), img_r)

    bg_l, bg_r = render_scene_pair([])
    cv2.imwrite(str(out_dir / "bg_left.png"), bg_l)
    cv2.imwrite(str(out_dir / "bg_right.png"), bg_r)

    student_tex = build_student_texture()
    object_tex = build_object_texture()

    mhs_w_cm, mhs_h_cm = 44.0, 82.0
    obj_w_cm, obj_h_cm = 24.0, 32.0

    local_mhs = np.array(
        [
            [-mhs_w_cm / 2, -mhs_h_cm / 2, 0.0],
            [mhs_w_cm / 2, -mhs_h_cm / 2, 0.0],
            [mhs_w_cm / 2, mhs_h_cm / 2, 0.0],
            [-mhs_w_cm / 2, mhs_h_cm / 2, 0.0],
        ],
        dtype=np.float64,
    )
    local_obj = np.array(
        [
            [-obj_w_cm / 2, -obj_h_cm / 2, 0.0],
            [obj_w_cm / 2, -obj_h_cm / 2, 0.0],
            [obj_w_cm / 2, obj_h_cm / 2, 0.0],
            [-obj_w_cm / 2, obj_h_cm / 2, 0.0],
        ],
        dtype=np.float64,
    )

    num_frames = 90
    fps = 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vid_l_path = out_dir / "video_left.mp4"
    vid_r_path = out_dir / "video_right.mp4"
    writer_l = cv2.VideoWriter(str(vid_l_path), fourcc, fps, (width, height))
    writer_r = cv2.VideoWriter(str(vid_r_path), fourcc, fps, (width, height))

    gt_frames = []
    for f_idx in range(num_frames):
        phase = (f_idx / max(num_frames - 1, 1)) * 2.0 * math.pi
        # Mahasiswa berdiri utuh di sisi kiri (-32 cm) pada jarak ~176 cm agar kepala hingga badan masuk penuh di frame.
        mhs_center = np.array([-32.0 + 2.0 * math.sin(phase), 8.0, 176.0 + 3.0 * math.cos(phase)], dtype=np.float64)
        mhs_3d = local_mhs + mhs_center.reshape(1, 3)

        # Objek berada di sisi kanan (+26 cm), bergerak maju-mundur (115 cm s/d 151 cm) dan berputar yaw pada paruh kedua.
        z_obj = 133.0 - 18.0 * math.cos(phase)
        x_obj = 26.0 + 3.0 * math.sin(phase)
        y_obj = 10.0
        yaw_deg = 0.0 if f_idx < 45 else 32.0 * math.sin(((f_idx - 45) / 45.0) * math.pi)
        yaw_rad = math.radians(yaw_deg)
        R_obj, _ = cv2.Rodrigues(np.array([0.0, yaw_rad, 0.0], dtype=np.float64))
        obj_center = np.array([x_obj, y_obj, z_obj], dtype=np.float64)
        obj_3d = (R_obj @ local_obj.T).T + obj_center.reshape(1, 3)

        frame_l, frame_r = render_scene_pair([(student_tex, mhs_3d), (object_tex, obj_3d)])
        writer_l.write(frame_l)
        writer_r.write(frame_r)

        dist_3d = float(np.linalg.norm(obj_center - mhs_center))
        apparent_w_cm = obj_w_cm * math.cos(yaw_rad)
        gt_frames.append(
            {
                "frame": f_idx,
                "z_obj_cm": round(z_obj, 3),
                "w_obj_true_cm": obj_w_cm,
                "w_obj_apparent_cm": round(apparent_w_cm, 3),
                "h_obj_cm": obj_h_cm,
                "yaw_deg": round(yaw_deg, 2),
                "z_mhs_cm": round(float(mhs_center[2]), 3),
                "w_mhs_cm": mhs_w_cm,
                "h_mhs_cm": mhs_h_cm,
                "dist_obj_mhs_3d_cm": round(dist_3d, 3),
            }
        )

    writer_l.release()
    writer_r.release()

    gt_payload = {
        "true_focal_left_px": 620.0,
        "true_baseline_cm": round(float(np.linalg.norm(T_stereo)), 4),
        "square_size_cm": square_cm,
        "inner_corners": [inner_cols, inner_rows],
        "object_true_width_cm": obj_w_cm,
        "object_true_height_cm": obj_h_cm,
        "student_true_width_cm": mhs_w_cm,
        "student_true_height_cm": mhs_h_cm,
        "frames": gt_frames,
    }
    (out_dir / "ground_truth.json").write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    print(f"[OK] Dataset stereo sintetis (18 pasang papan catur + video 90 frame) siap di: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generator dataset simulasi stereo 3D ber-ground-truth.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthetic"), help="Folder keluaran data sintetis")
    args = parser.parse_args()
    generate_synthetic_dataset(args.out_dir)


if __name__ == "__main__":
    main()
