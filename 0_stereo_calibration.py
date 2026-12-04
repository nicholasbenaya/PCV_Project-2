import argparse
import time
from pathlib import Path
from typing import List, Optional, Tuple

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


def calibrate_from_folders(
    left_dir: Path,
    right_dir: Path,
    pattern_size: Tuple[int, int],
    square_size_cm: float,
    out_npz: Path,
    epipolar_preview_path: Path,
    expected_baseline_cm: Optional[float] = None,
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
    image_size = None
    sample_pair = None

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
            img_points_l.append(corners_l)
            img_points_r.append(corners_r)
            if sample_pair is None:
                sample_pair = (img_l, img_r, corners_l, corners_r)

    if len(obj_points) < 6 or image_size is None or sample_pair is None:
        raise RuntimeError(
            f"Hanya {len(obj_points)} pasang papan catur valid yang terdeteksi (minimal 6 pasang diperlukan)."
        )

    print(f"[INFO] Pasangan papan catur valid: {len(obj_points)}/{len(left_files)}")
    # Batasi model distorsi ke k1 saja agar kalibrasi webcam nyata tidak overfit ketika papan catur agak jauh.
    calib_flags = (
        cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K2
        | cv2.CALIB_FIX_K3
        | cv2.CALIB_FIX_PRINCIPAL_POINT
    )
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(obj_points, img_points_l, image_size, None, None, flags=calib_flags)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(obj_points, img_points_r, image_size, None, None, flags=calib_flags)

    stereo_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms_stereo, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj_points,
        img_points_l,
        img_points_r,
        K1,
        D1,
        K2,
        D2,
        image_size,
        criteria=stereo_criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )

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

    render_epipolar_verification(sample_pair[0], sample_pair[1], pattern_size, calib, epipolar_preview_path)
    print(
        f"[OK] Kalibrasi selesai | RMS Kiri: {rms_l:.3f} px | RMS Kanan: {rms_r:.3f} px | "
        f"RMS Stereo: {rms_stereo:.3f} px"
    )
    print(
        f"[OK] Focal Rectified: {calib.focal_px:.2f} px | Baseline Terukur: {calib.baseline_cm:.2f} cm | "
        f"Disimpan ke: {out_npz}"
    )
    if expected_baseline_cm is not None and calib.baseline_cm > 1e-3:
        ratio = float(expected_baseline_cm) / float(calib.baseline_cm)
        if abs(ratio - 1.0) > 0.08:
            implied_sq = float(square_size_cm) * ratio
            print(
                f"[PERINGATAN] Baseline terukur ({calib.baseline_cm:.2f} cm) berbeda dari target "
                f"({expected_baseline_cm:.2f} cm). Kemungkinan ukuran kotak sebenarnya ~{implied_sq:.2f} cm."
            )
        else:
            print(
                f"[OK] Baseline terukur ({calib.baseline_cm:.2f} cm) sesuai dengan target "
                f"({expected_baseline_cm:.2f} cm)."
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

    print("Kontrol Kalibrasi Live: [SPASI] Ambil Foto | [A] Toggle Auto-Capture 2s | [C] Kalibrasi Sekarang | [Q] Keluar")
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

            vis_l = frame_l.copy()
            vis_r = frame_r.copy()
            if ok_l:
                cv2.drawChessboardCorners(vis_l, pattern_size, c_l, ok_l)
            if ok_r:
                cv2.drawChessboardCorners(vis_r, pattern_size, c_r, ok_r)

            now = time.perf_counter()
            if auto_capture and both_ok and (now - last_auto_time >= 2.0):
                cv2.imwrite(str(left_dir / f"pair_{pair_idx:02d}.png"), frame_l)
                cv2.imwrite(str(right_dir / f"pair_{pair_idx:02d}.png"), frame_r)
                pair_idx += 1
                last_auto_time = now
                print(f"[AUTO-CAPTURE] Tersimpan pasangan #{pair_idx}")

            canvas = np.hstack([vis_l, vis_r])
            badge_color = (40, 230, 90) if both_ok else (40, 90, 245)
            state_txt = "CHESSBOARD LOCKED (Siap Capture)" if both_ok else "Cari Papan Catur di Kedua Kamera..."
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
            cv2.imshow("0. Kalibrasi Stereo Kamera (Papan Catur)", canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("a"):
                auto_capture = not auto_capture
            elif key == ord(" ") and both_ok:
                cv2.imwrite(str(left_dir / f"pair_{pair_idx:02d}.png"), frame_l)
                cv2.imwrite(str(right_dir / f"pair_{pair_idx:02d}.png"), frame_r)
                pair_idx += 1
                print(f"[CAPTURE] Tersimpan pasangan #{pair_idx}")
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
    )
    if args.show:
        img = cv2.imread(str(args.epipolar_out))
        if img is not None:
            cv2.imshow("Verifikasi Garis Epipolar", cv2.resize(img, (0, 0), fx=0.75, fy=0.75))
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
