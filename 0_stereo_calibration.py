import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.calibration_io import StereoCalibrationData, save_stereo_calibration
from core.camera_order import resolve_stereo_indices, save_camera_order
from core.camera_stream import FPSMeter, StereoVideoStream, parse_source


def find_corners_subpix(
    gray: np.ndarray,
    pattern_size: Tuple[int, int],
    fast_live: bool = False,
) -> Tuple[bool, np.ndarray]:
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    if fast_live:
        # Gunakan resolusi penuh dengan FAST_CHECK saja agar papan catur kecil tetap mudah terdeteksi tanpa lag.
        found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    else:
        found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
        if not found:
            found, corners = cv2.findChessboardCorners(
                gray, pattern_size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
            )

    if found and corners is not None:
        # Sesuaikan jendela cornerSubPix agar tidak lebih besar dari ukuran kotak papan catur di gambar.
        pts = np.asarray(corners).reshape(-1, 2)
        step = float(np.linalg.norm(pts[1] - pts[0]))
        win = max(3, min(7, int(step * 0.35)))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
        corners = cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), criteria)
    return found, corners


def _joint_stereo_calibration(
    obj_points: List[np.ndarray],
    img_l: List[np.ndarray],
    img_r: List[np.ndarray],
    image_size: Tuple[int, int],
    same_focal: bool = True,
) -> Dict[str, Any]:
    # Batasi model distorsi ke k1 saja agar kalibrasi webcam nyata tidak overfit ketika papan catur agak jauh.
    calib_flags = (
        cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K2
        | cv2.CALIB_FIX_K3
        | cv2.CALIB_FIX_PRINCIPAL_POINT
    )
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(obj_points, img_l, image_size, None, None, flags=calib_flags)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(obj_points, img_r, image_size, None, None, flags=calib_flags)

    # Optimasi bersama intrinsik + ekstrinsik memakai hasil mono sebagai tebakan awal agar Tz tidak menyimpang.
    stereo_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    stereo_flags = calib_flags | cv2.CALIB_USE_INTRINSIC_GUESS
    if same_focal:
        stereo_flags |= cv2.CALIB_SAME_FOCAL_LENGTH

    out = cv2.stereoCalibrateExtended(
        obj_points,
        img_l,
        img_r,
        K1,
        D1,
        K2,
        D2,
        image_size,
        np.eye(3),
        np.zeros((3, 1)),
        flags=stereo_flags,
        criteria=stereo_criteria,
    )
    if len(out) != 12:
        raise RuntimeError(f"Output cv2.stereoCalibrateExtended tidak terduga: {len(out)} nilai (seharusnya 12).")

    rms_stereo, K1, D1, K2, D2, R, T, E, F, _, _, per_view_raw = out
    per_view = np.asarray(per_view_raw, dtype=np.float64).reshape(len(obj_points), -1).max(axis=1)
    return {
        "rms_l": float(rms_l),
        "rms_r": float(rms_r),
        "rms_stereo": float(rms_stereo),
        "K1": K1,
        "D1": D1,
        "K2": K2,
        "D2": D2,
        "R": R,
        "T": T,
        "E": E,
        "F": F,
        "per_view": per_view,
    }


def report_calibration_quality(
    calib: StereoCalibrationData,
    T: np.ndarray,
    P1: np.ndarray,
    image_size: Tuple[int, int],
    expected_baseline_cm: Optional[float],
    used_names: List[str],
    rejected_names: List[str],
    out_npz: Path,
) -> None:
    t_vec = np.asarray(T, dtype=np.float64).ravel()
    b_norm = float(np.linalg.norm(t_vec))
    tz_ratio = abs(float(t_vec[2])) / max(b_norm, 1e-6)
    ty_ratio = abs(float(t_vec[1])) / max(b_norm, 1e-6)
    w = float(image_size[0])
    cx_rect = float(P1[0, 2])
    cx_off = abs(cx_rect - w * 0.5) / max(w, 1.0)

    reasons: List[str] = []

    if calib.rms_stereo <= 0.6:
        print(f"[OK] RMS stereo {calib.rms_stereo:.3f} px (<= 0.60 px)")
    else:
        msg = f"RMS stereo tinggi ({calib.rms_stereo:.3f} px > 0.60 px)"
        reasons.append(msg)
        print(f"[PERINGATAN] {msg}")

    if tz_ratio <= 0.10:
        print(f"[OK] Translasi Z relatif {tz_ratio * 100:.1f}% ({t_vec[2]:+.2f} cm, <= 10%)")
    else:
        msg = f"Translasi Z relatif besar ({tz_ratio * 100:.1f}% / {t_vec[2]:+.2f} cm, > 10%)"
        reasons.append(msg)
        print(f"[PERINGATAN] {msg}")

    if ty_ratio <= 0.10:
        print(f"[OK] Translasi Y relatif {ty_ratio * 100:.1f}% ({t_vec[1]:+.2f} cm, <= 10%)")
    else:
        msg = f"Translasi Y relatif besar ({ty_ratio * 100:.1f}% / {t_vec[1]:+.2f} cm, > 10%)"
        reasons.append(msg)
        print(f"[PERINGATAN] {msg}")

    if cx_off <= 0.15:
        print(f"[OK] Principal point X rektifikasi {cx_rect:.1f} px (deviasi {cx_off * 100:.1f}%, <= 15%)")
    else:
        msg = f"Principal point X rektifikasi bergeser jauh ({cx_rect:.1f} px, deviasi {cx_off * 100:.1f}% > 15%)"
        reasons.append(msg)
        print(f"[PERINGATAN] {msg}")

    if expected_baseline_cm is not None and calib.baseline_cm > 1e-3:
        ratio = float(expected_baseline_cm) / float(calib.baseline_cm)
        diff_frac = abs(float(calib.baseline_cm) / float(expected_baseline_cm) - 1.0)
        if diff_frac <= 0.15:
            print(
                f"[OK] Baseline terukur ({calib.baseline_cm:.2f} cm) sesuai dengan target "
                f"({expected_baseline_cm:.2f} cm)."
            )
        else:
            implied_sq = float(calib.square_size_cm) * ratio
            msg = (
                f"Baseline terukur ({calib.baseline_cm:.2f} cm) berbeda dari target "
                f"({expected_baseline_cm:.2f} cm), kemungkinan ukuran kotak ~{implied_sq:.2f} cm"
            )
            reasons.append(msg)
            print(f"[PERINGATAN] {msg}.")

    quality_ok = len(reasons) == 0
    if quality_ok:
        print("KUALITAS KALIBRASI: BAGUS")
    else:
        print(f"KUALITAS KALIBRASI: PERLU ULANG ({'; '.join(reasons)})")

    summary_path = out_npz.with_name(f"{out_npz.stem}_summary.json")
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["pairs_used"] = used_names
        summary["pairs_rejected"] = rejected_names
        summary["tz_ratio"] = round(tz_ratio, 4)
        summary["quality_ok"] = quality_ok
        summary["quality_notes"] = reasons
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def calibrate_from_folders(
    left_dir: Path,
    right_dir: Path,
    pattern_size: Tuple[int, int],
    square_size_cm: float,
    out_npz: Path,
    epipolar_preview_path: Path,
    expected_baseline_cm: Optional[float] = None,
    same_focal: bool = True,
    reject_outliers: bool = True,
) -> StereoCalibrationData:
    left_files = sorted(list(left_dir.glob("*.png")) + list(left_dir.glob("*.jpg")))
    right_files = sorted(list(right_dir.glob("*.png")) + list(right_dir.glob("*.jpg")))
    if len(left_files) == 0 or len(left_files) != len(right_files):
        raise ValueError(
            f"Jumlah foto kiri ({len(left_files)}) dan kanan ({len(right_files)}) kosong atau tidak sama."
        )

    cols, rows = pattern_size
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(square_size_cm)

    obj_points: List[np.ndarray] = []
    img_points_l: List[np.ndarray] = []
    img_points_r: List[np.ndarray] = []
    pair_files: List[Tuple[Path, Path]] = []
    image_size = None

    for lf, rf in zip(left_files, right_files):
        img_l = cv2.imread(str(lf))
        img_r = cv2.imread(str(rf))
        if img_l is None or img_r is None:
            continue
        if image_size is None:
            image_size = (img_l.shape[1], img_l.shape[0])

        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
        ok_l, corners_l = find_corners_subpix(gray_l, pattern_size)
        ok_r, corners_r = find_corners_subpix(gray_r, pattern_size)
        if ok_l and ok_r:
            obj_points.append(objp)
            img_points_l.append(np.asarray(corners_l).reshape(-1, 1, 2).astype(np.float32))
            img_points_r.append(np.asarray(corners_r).reshape(-1, 1, 2).astype(np.float32))
            pair_files.append((lf, rf))

    if len(obj_points) < 6 or image_size is None or not pair_files:
        raise RuntimeError(
            f"Hanya {len(obj_points)} pasang papan catur valid yang terdeteksi (minimal 6 pasang diperlukan)."
        )

    print(f"[INFO] Pasangan papan catur valid: {len(obj_points)}/{len(left_files)}")

    keep_idx = list(range(len(obj_points)))
    res = _joint_stereo_calibration(obj_points, img_points_l, img_points_r, image_size, same_focal=same_focal)
    rejected_names: List[str] = []

    if reject_outliers:
        for _ in range(3):
            pv = res["per_view"]
            thr = max(2.0 * float(np.median(pv)), 0.5)
            next_idx = [keep_idx[i] for i in range(len(keep_idx)) if pv[i] <= thr]
            if len(next_idx) == len(keep_idx) or len(next_idx) < 8:
                break
            for i in range(len(keep_idx)):
                if pv[i] > thr:
                    fname = pair_files[keep_idx[i]][0].name
                    rejected_names.append(fname)
                    print(f"[INFO] Pasangan dibuang: {fname} (error {pv[i]:.2f} px)")
            keep_idx = next_idx
            res = _joint_stereo_calibration(
                [obj_points[i] for i in keep_idx],
                [img_points_l[i] for i in keep_idx],
                [img_points_r[i] for i in keep_idx],
                image_size,
                same_focal=same_focal,
            )

    used_names = [pair_files[i][0].name for i in keep_idx]
    K1, D1, K2, D2 = res["K1"], res["D1"], res["K2"], res["D2"]
    R, T, E, F = res["R"], res["T"], res["E"], res["F"]
    rms_l, rms_r, rms_stereo = res["rms_l"], res["rms_r"], res["rms_stereo"]

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, image_size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.4
    )

    calib = save_stereo_calibration(
        out_npz,
        image_size,
        K1,
        D1,
        K2,
        D2,
        R,
        T,
        E,
        F,
        R1,
        R2,
        P1,
        P2,
        Q,
        rms_l,
        rms_r,
        rms_stereo,
        square_size_cm,
    )

    sample_l = cv2.imread(str(pair_files[keep_idx[0]][0]))
    sample_r = cv2.imread(str(pair_files[keep_idx[0]][1]))
    if sample_l is not None and sample_r is not None:
        render_epipolar_verification(sample_l, sample_r, pattern_size, calib, epipolar_preview_path)

    print(
        f"[OK] Kalibrasi selesai | RMS Kiri: {rms_l:.3f} px | RMS Kanan: {rms_r:.3f} px | "
        f"RMS Stereo: {rms_stereo:.3f} px"
    )
    print(
        f"[OK] Focal Rectified: {calib.focal_px:.2f} px | Baseline Terukur: {calib.baseline_cm:.2f} cm | "
        f"Disimpan ke: {out_npz}"
    )
    report_calibration_quality(
        calib,
        T,
        P1,
        image_size,
        expected_baseline_cm,
        used_names,
        rejected_names,
        out_npz,
    )
    return calib


def render_epipolar_verification(
    raw_l: np.ndarray,
    raw_r: np.ndarray,
    pattern_size: Tuple[int, int],
    calib: StereoCalibrationData,
    save_path: Path,
) -> np.ndarray:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    vis_raw_l = raw_l.copy()
    vis_raw_r = raw_r.copy()
    ok_l, c_l = find_corners_subpix(cv2.cvtColor(raw_l, cv2.COLOR_BGR2GRAY), pattern_size)
    ok_r, c_r = find_corners_subpix(cv2.cvtColor(raw_r, cv2.COLOR_BGR2GRAY), pattern_size)
    if ok_l:
        cv2.drawChessboardCorners(vis_raw_l, pattern_size, c_l, ok_l)
    if ok_r:
        cv2.drawChessboardCorners(vis_raw_r, pattern_size, c_r, ok_r)

    rect_l = cv2.remap(raw_l, calib.map1x, calib.map1y, cv2.INTER_LINEAR)
    rect_r = cv2.remap(raw_r, calib.map2x, calib.map2y, cv2.INTER_LINEAR)
    ok_rl, rc_l = find_corners_subpix(cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY), pattern_size)
    ok_rr, rc_r = find_corners_subpix(cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY), pattern_size)
    if ok_rl:
        cv2.drawChessboardCorners(rect_l, pattern_size, rc_l, ok_rl)
    if ok_rr:
        cv2.drawChessboardCorners(rect_r, pattern_size, rc_r, ok_rr)

    top_row = np.hstack([vis_raw_l, vis_raw_r])
    bot_row = np.hstack([rect_l, rect_r])
    for y in range(56, bot_row.shape[0], 32):
        cv2.line(bot_row, (0, y), (bot_row.shape[1], y), (0, 225, 85), 1)

    cv2.rectangle(top_row, (0, 0), (top_row.shape[1], 40), (20, 22, 26), -1)
    cv2.putText(
        top_row,
        "SEBELUM RECTIFICATION (Distorsi Lensa & Sudut Kamera Asli)",
        (18, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (90, 220, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(bot_row, (0, 0), (bot_row.shape[1], 40), (20, 22, 26), -1)
    cv2.putText(
        bot_row,
        f"SESUDAH STEREO RECTIFICATION | RMS: {calib.rms_stereo:.3f} px | f: {calib.focal_px:.1f} px | Baseline: {calib.baseline_cm:.2f} cm",
        (18, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (95, 250, 130),
        2,
        cv2.LINE_AA,
    )

    grid = np.vstack([top_row, bot_row])
    cv2.imwrite(str(save_path), grid)
    return grid


def run_interactive_capture(args: argparse.Namespace) -> None:
    sbs_src = parse_source(args.sbs) if args.sbs is not None else None
    left_in, right_in = resolve_stereo_indices(args.left, args.right)
    stream = StereoVideoStream(
        left_src=parse_source(left_in),
        right_src=parse_source(right_in),
        sbs_src=sbs_src,
        width=args.width,
        height=args.height,
        loop_video=False,
    )
    if not stream.is_opened():
        raise RuntimeError("Kamera kiri/kanan tidak dapat dibuka. Cek koneksi USB/DroidCam atau gunakan --from-folder.")

    left_dir = args.capture_dir / "calib_left"
    right_dir = args.capture_dir / "calib_right"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)

    pattern_size = (args.cols, args.rows)
    pair_idx = len(list(left_dir.glob("*.png")))
    auto_capture = False
    last_auto_time = 0.0
    fps_meter = FPSMeter()
    frame_tick = 0
    ok_l, ok_r = False, False
    c_l, c_r = None, None
    order_checked = False
    prev_l: Optional[np.ndarray] = None
    prev_r: Optional[np.ndarray] = None
    still_frames = 0
    pending_capture = False
    last_saved_center: Optional[np.ndarray] = None
    last_saved_width: Optional[float] = None

    def save_pair(fl: np.ndarray, fr: np.ndarray, left_pts: Optional[np.ndarray], tag: str) -> None:
        nonlocal pair_idx, last_saved_center, last_saved_width, still_frames
        cv2.imwrite(str(left_dir / f"pair_{pair_idx:02d}.png"), fl)
        cv2.imwrite(str(right_dir / f"pair_{pair_idx:02d}.png"), fr)
        pair_idx += 1
        if left_pts is not None:
            last_saved_center = left_pts.mean(axis=0).copy()
            last_saved_width = float(np.ptp(left_pts[:, 0]))
        still_frames = 0
        print(f"{tag} Tersimpan pasangan #{pair_idx}")

    print(
        "Kontrol Kalibrasi Live: [SPASI] Ambil Foto (tersimpan saat papan diam) | "
        "[A] Auto-Capture Pose Baru Saat Diam | [C] Kalibrasi Sekarang | [Q] Keluar"
    )
    try:
        while True:
            ok, frame_l, frame_r = stream.read()
            if not ok:
                break
            fps_val, _ = fps_meter.tick_frame()
            frame_tick += 1

            # Deteksi papan catur tiap 3 frame dan lewati kamera kanan bila kamera kiri belum mendeteksi.
            if frame_tick % 3 == 0 or (ok_l and ok_r):
                gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
                ok_l, c_l = find_corners_subpix(gray_l, pattern_size, fast_live=True)
                if ok_l:
                    gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)
                    ok_r, c_r = find_corners_subpix(gray_r, pattern_size, fast_live=True)
                else:
                    ok_r, c_r = False, None

            both_ok = ok_l and ok_r and c_l is not None and c_r is not None
            if both_ok and not order_checked:
                order_checked = True
                disp_mean = float(
                    np.mean(np.asarray(c_l).reshape(-1, 2)[:, 0])
                    - np.mean(np.asarray(c_r).reshape(-1, 2)[:, 0])
                )
                if disp_mean < -3.0:
                    stream.swap()
                    frame_l, frame_r = frame_r, frame_l
                    ok_l, ok_r = ok_r, ok_l
                    c_l, c_r = c_r, c_l
                    print(
                        f"[INFO] Urutan kamera tertukar, otomatis ditukar: "
                        f"kiri={stream.left_src}, kanan={stream.right_src} (dx papan={disp_mean:.1f} px)"
                    )
                if isinstance(stream.left_src, int) and isinstance(stream.right_src, int):
                    save_camera_order(stream.left_src, stream.right_src)

            # Gerbang ketenangan mencegah capture saat papan bergerak karena webcam tidak tersinkron hardware.
            pts_l: Optional[np.ndarray] = None
            size_hint = ""
            if both_ok:
                pts_l = np.asarray(c_l, dtype=np.float32).reshape(-1, 2)
                pts_r = np.asarray(c_r, dtype=np.float32).reshape(-1, 2)
                if prev_l is not None and prev_r is not None and prev_l.shape == pts_l.shape and prev_r.shape == pts_r.shape:
                    motion_l = float(np.mean(np.linalg.norm(pts_l - prev_l, axis=1)))
                    motion_r = float(np.mean(np.linalg.norm(pts_r - prev_r, axis=1)))
                    motion = max(motion_l, motion_r)
                    still_frames = still_frames + 1 if motion < 0.7 else 0
                else:
                    still_frames = 0
                prev_l = pts_l.copy()
                prev_r = pts_r.copy()
                if float(np.ptp(pts_l[:, 0])) < 0.25 * float(frame_l.shape[1]):
                    size_hint = "Dekatkan papan (50-90 cm)"
            else:
                still_frames = 0
                prev_l = None
                prev_r = None
            is_still = still_frames >= 5

            vis_l = frame_l.copy()
            vis_r = frame_r.copy()
            if ok_l:
                cv2.drawChessboardCorners(vis_l, pattern_size, c_l, ok_l)
            if ok_r:
                cv2.drawChessboardCorners(vis_r, pattern_size, c_r, ok_r)

            now = time.perf_counter()
            if pending_capture and both_ok and is_still:
                save_pair(frame_l, frame_r, pts_l, "[CAPTURE]")
                pending_capture = False
                last_auto_time = now
            elif auto_capture and both_ok and is_still and (now - last_auto_time >= 1.5):
                is_new_pose = last_saved_center is None or last_saved_width is None
                if not is_new_pose and pts_l is not None:
                    cur_center = pts_l.mean(axis=0)
                    cur_width = float(np.ptp(pts_l[:, 0]))
                    center_moved = float(np.linalg.norm(cur_center - last_saved_center)) > 40.0
                    width_changed = abs(cur_width - last_saved_width) / max(last_saved_width, 1.0) > 0.12
                    is_new_pose = center_moved or width_changed
                if is_new_pose:
                    save_pair(frame_l, frame_r, pts_l, "[AUTO-CAPTURE]")
                    last_auto_time = now

            canvas = np.hstack([vis_l, vis_r])
            if pending_capture:
                badge_color = (0, 200, 255)
                state_txt = "Menunggu papan diam..."
            elif both_ok and is_still:
                badge_color = (40, 230, 90)
                state_txt = "DIAM - siap capture"
            elif both_ok:
                badge_color = (0, 165, 255)
                state_txt = "Papan bergerak, tahan diam"
            else:
                badge_color = (40, 90, 245)
                state_txt = "Cari Papan Catur di Kedua Kamera..."

            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 42), (24, 24, 24), -1)
            cv2.putText(
                canvas,
                f"FPS: {fps_val:.1f} | Pairs: {pair_idx} | Auto[A]: {'ON' if auto_capture else 'OFF'} | {state_txt}",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                badge_color,
                2,
                cv2.LINE_AA,
            )
            if size_hint:
                cv2.rectangle(canvas, (0, canvas.shape[0] - 34), (360, canvas.shape[0]), (24, 24, 24), -1)
                cv2.putText(
                    canvas,
                    size_hint,
                    (14, canvas.shape[0] - 11),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 200, 255),
                    2,
                    cv2.LINE_AA,
                )
            cv2.imshow("0. Kalibrasi Stereo Kamera (Papan Catur)", canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("a"):
                auto_capture = not auto_capture
            elif key == ord(" "):
                if not pending_capture and not (both_ok and is_still):
                    print("[TUNGGU] Tahan papan diam...")
                pending_capture = True
            elif key == ord("c"):
                if pair_idx < 6:
                    print(f"[WARN] Baru ada {pair_idx} pasang foto. Ambil minimal 6-15 pasang dari sudut berbeda.")
                else:
                    calib = calibrate_from_folders(
                        left_dir,
                        right_dir,
                        pattern_size,
                        args.square_cm,
                        args.out,
                        args.epipolar_out,
                        expected_baseline_cm=args.expected_baseline_cm,
                        same_focal=not args.no_same_focal,
                        reject_outliers=not args.no_reject,
                    )
                    preview = cv2.imread(str(args.epipolar_out))
                    if preview is not None:
                        preview_small = cv2.resize(preview, (0, 0), fx=0.75, fy=0.75)
                        cv2.imshow("Hasil Verifikasi Garis Epipolar Stereo", preview_small)
                    print(f"[READY] Baseline = {calib.baseline_cm:.2f} cm. Tekan [Q] untuk lanjut ke pengukuran.")
    finally:
        stream.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="0. Kalibrasi Stereo Kamera dengan Papan Catur.")
    parser.add_argument("--mode", choices=["live", "folder", "synthetic"], default="live", help="Sumber citra kalibrasi")
    parser.add_argument("--left", default=None, help="Indeks/URL kamera kiri untuk mode live (default: otomatis/tersimpan)")
    parser.add_argument("--right", default=None, help="Indeks/URL kamera kanan untuk mode live (default: otomatis/tersimpan)")
    parser.add_argument("--sbs", default=None, help="Indeks kamera stereo side-by-side tunggal")
    parser.add_argument("--width", type=int, default=640, help="Lebar resolusi kamera")
    parser.add_argument("--height", type=int, default=480, help="Tinggi resolusi kamera")
    parser.add_argument("--cols", type=int, default=9, help="Jumlah sudut dalam horizontal papan catur")
    parser.add_argument("--rows", type=int, default=6, help="Jumlah sudut dalam vertikal papan catur")
    parser.add_argument("--square-cm", type=float, default=2.5, help="Ukuran sisi 1 kotak papan catur dalam cm")
    parser.add_argument(
        "--expected-baseline-cm",
        type=float,
        default=None,
        help="Jarak antar lensa kamera fisik (cm) untuk memverifikasi skala kalibrasi",
    )
    parser.add_argument("--capture-dir", type=Path, default=Path("data/raw_captures"), help="Folder foto papan catur")
    parser.add_argument("--out", type=Path, default=Path("data/stereo_params.npz"), help="File parameter hasil kalibrasi")
    parser.add_argument(
        "--epipolar-out",
        type=Path,
        default=Path("results/0_epipolar_rectification.png"),
        help="Gambar bukti garis epipolar lurus",
    )
    parser.add_argument("--show", action="store_true", help="Tampilkan jendela verifikasi hasil kalibrasi")
    parser.add_argument(
        "--no-same-focal",
        action="store_true",
        help="Jangan samakan panjang fokus kedua kamera saat kalibrasi stereo gabungan",
    )
    parser.add_argument(
        "--no-reject",
        action="store_true",
        help="Jangan buang pasangan foto dengan error proyeksi ulang tinggi secara otomatis",
    )
    args = parser.parse_args()

    if args.mode == "live":
        run_interactive_capture(args)
        return

    if args.mode == "synthetic":
        syn_dir = Path("data/synthetic")
        if not (syn_dir / "calib_left").exists():
            from tools.generate_synthetic_demo import generate_synthetic_dataset

            generate_synthetic_dataset(syn_dir, args.cols, args.rows, args.square_cm)
        left_dir = syn_dir / "calib_left"
        right_dir = syn_dir / "calib_right"
    else:
        left_dir = args.capture_dir / "calib_left"
        right_dir = args.capture_dir / "calib_right"

    calibrate_from_folders(
        left_dir,
        right_dir,
        (args.cols, args.rows),
        args.square_cm,
        args.out,
        args.epipolar_out,
        expected_baseline_cm=args.expected_baseline_cm,
        same_focal=not args.no_same_focal,
        reject_outliers=not args.no_reject,
    )
    if args.show:
        img = cv2.imread(str(args.epipolar_out))
        if img is not None:
            cv2.imshow("Verifikasi Garis Epipolar", cv2.resize(img, (0, 0), fx=0.75, fy=0.75))
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
