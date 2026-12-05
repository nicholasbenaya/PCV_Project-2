import argparse
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from core.calibration_io import load_stereo_calibration
from core.camera_order import ensure_camera_order, resolve_stereo_indices
from core.camera_stream import FPSMeter, StereoVideoStream, parse_source
from core.detector import ClassicalSceneDetector, HSV_OBJECT_PRESETS
from core.hud_renderer import (
    draw_entity_measurement,
    draw_label_box,
    draw_pair_distance,
    draw_ruler_segment,
    draw_top_bar,
)
from core.stereo_depth import StereoDepthEngine


def resolve_inputs(args: argparse.Namespace) -> Tuple[str, str, Optional[Path]]:
    if args.mode == "synthetic":
        syn_dir = Path("data/synthetic")
        if not (syn_dir / "video_left.mp4").exists():
            from tools.generate_synthetic_demo import generate_synthetic_dataset

            generate_synthetic_dataset(syn_dir)
        bg_path = syn_dir / "bg_left.png"
        return str(syn_dir / "video_left.mp4"), str(syn_dir / "video_right.mp4"), bg_path
    bg_candidate = Path(args.bg_left) if args.bg_left else None
    if args.mode == "live":
        left_in, right_in = resolve_stereo_indices(args.left, args.right)
    else:
        left_in = args.left if args.left is not None else "1"
        right_in = args.right if args.right is not None else "2"
    return left_in, right_in, bg_candidate


def find_matching_bg_right(bg_left_path: Path) -> Optional[Path]:
    if "left" not in bg_left_path.name:
        return None
    candidate = bg_left_path.with_name(bg_left_path.name.replace("left", "right"))
    if candidate != bg_left_path and candidate.exists():
        return candidate
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="1 & 2. Pengukuran Jarak/Tinggi/Lebar Objek & Mahasiswa dengan Stereo Kamera + FPS."
    )
    parser.add_argument("--mode", choices=["live", "video", "synthetic"], default="live", help="Mode sumber input")
    parser.add_argument("--left", default=None, help="Indeks kamera atau path video kiri (default: otomatis/tersimpan)")
    parser.add_argument("--right", default=None, help="Indeks kamera atau path video kanan (default: otomatis/tersimpan)")
    parser.add_argument("--sbs", default=None, help="Indeks/file video stereo side-by-side tunggal")
    parser.add_argument("--no-auto-order", action="store_true", help="Matikan pengecekan urutan kamera kiri/kanan otomatis")
    parser.add_argument("--bg-left", default=None, help="Path foto background kosong kamera kiri (opsional)")
    parser.add_argument("--calib", type=Path, default=Path("data/stereo_params.npz"), help="File parameter kalibrasi")
    parser.add_argument(
        "--color",
        choices=list(HSV_OBJECT_PRESETS.keys()),
        default=None,
        help="Preset warna objek opsional (default: warna [K] tersimpan atau deteksi otomatis)",
    )
    parser.add_argument("--matcher", choices=["sgbm", "bm"], default="sgbm", help="Algoritma stereo matching")
    parser.add_argument("--max-range-cm", type=float, default=800.0, help="Batas jarak maksimum valid (cm)")
    parser.add_argument("--bg-delay", type=float, default=5.0, help="Jeda hitung mundur sebelum rekam background (detik)")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa GUI dan simpan hasil ke folder results/")
    parser.add_argument("--max-frames", type=int, default=90, help="Batas frame pada mode headless")
    parser.add_argument(
        "--snapshot-out",
        type=Path,
        default=Path("results/1_stereo_measurement_demo.png"),
        help="Lokasi tangkapan layar hasil pengukuran stereo",
    )
    args = parser.parse_args()

    calib = load_stereo_calibration(args.calib)
    left_in, right_in, bg_left_path = resolve_inputs(args)
    sbs_src = parse_source(args.sbs) if args.sbs is not None else None

    stream = StereoVideoStream(
        left_src=parse_source(left_in),
        right_src=parse_source(right_in),
        sbs_src=sbs_src,
        width=calib.image_size[0],
        height=calib.image_size[1],
        loop_video=not args.headless,
    )
    if not stream.is_opened():
        raise RuntimeError("Stream stereo gagal dibuka. Cek argumen --left dan --right.")

    engine = StereoDepthEngine(calib, matcher_type=args.matcher, max_range_cm=args.max_range_cm)
    rect_warning = ""
    if args.mode == "live" and not args.no_auto_order:
        _, best_dy = ensure_camera_order(stream, engine)
        if best_dy > 3.0:
            rect_warning = f"Kalibrasi tidak cocok dengan posisi kamera (dy {best_dy:.0f} px): kalibrasi ulang"

    detector = ClassicalSceneDetector(
        color_preset=args.color,
        focal_px=calib.focal_px,
        baseline_cm=calib.baseline_cm,
        max_range_cm=args.max_range_cm,
        load_saved_color=(args.mode != "synthetic"),
    )
    fps_meter = FPSMeter()

    bg_loaded = False
    if bg_left_path is not None and bg_left_path.exists():
        bg_raw_l = cv2.imread(str(bg_left_path))
        if bg_raw_l is not None:
            bg_rect_l = cv2.remap(bg_raw_l, calib.map1x, calib.map1y, cv2.INTER_LINEAR)
            bg_right_path = find_matching_bg_right(bg_left_path)
            if bg_right_path is not None:
                bg_raw_r = cv2.imread(str(bg_right_path))
                if bg_raw_r is not None:
                    bg_rect_r = cv2.remap(bg_raw_r, calib.map2x, calib.map2y, cv2.INTER_LINEAR)
                    bg_disp = engine.compute_disparity(bg_rect_l, bg_rect_r)
                    detector.set_background(bg_rect_l, bg_disp)
                    bg_loaded = True
            if not bg_loaded:
                detector.set_background(bg_rect_l)
                bg_loaded = True

    if not bg_loaded:
        delay = args.bg_delay if args.mode == "live" else 0.0
        detector.begin_background_capture(20, delay_sec=delay)
        if args.mode == "video":
            print("[INFO] Tanpa --bg-left: 20 frame awal video direkam sebagai background (pastikan frame awal kosong).")
        elif args.mode == "live" and not args.headless:
            print(f"[INFO] Keluar dari jangkauan kamera (bawa objeknya juga) selama {delay:.1f} detik untuk merekam background otomatis.")

    ruler_pts: List[Tuple[int, int]] = []
    pick_hsv_next_click = False
    latest_rect_left: Optional[np.ndarray] = None

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal pick_hsv_next_click, ruler_pts
        if event != cv2.EVENT_LBUTTONDOWN or latest_rect_left is None:
            return
        if x >= calib.image_size[0]:
            return
        if pick_hsv_next_click:
            lo, hi = detector.pick_object_hsv_at(latest_rect_left, x, y)
            pick_hsv_next_click = False
            print(f"[HSV PICKER] Warna objek disimpan: {lo} s/d {hi}")
            return
        if len(ruler_pts) >= 2:
            ruler_pts = [(x, y)]
        else:
            ruler_pts.append((x, y))

    win_name = "1 & 2. Pengukuran Stereo Kamera + FPS (Kiri: Metrik 3D | Kanan: Disparity Map)"
    if not args.headless:
        cv2.namedWindow(win_name)
        cv2.setMouseCallback(win_name, on_mouse)
        print(
            "Kontrol Interaktif:\n"
            "  [B] Rekam ulang background    [K] Klik objek untuk simpan warna HSV\n"
            "  [X] Hapus warna objek [K]     [O] Pilih kotak ROI Objek\n"
            "  [M] Pilih kotak ROI Mahasiswa [R] Reset ROI & mistar 3D\n"
            "  [G] Ganti SGBM / BM (FPS)     [S]/[C] Simpan screenshot   [Q] Keluar"
        )

    frame_count = 0
    saved_snapshot = False
    try:
        while True:
            t0 = time.perf_counter()
            ok, raw_l, raw_r = stream.read()
            if not ok or raw_l is None or raw_r is None:
                break

            rect_l, rect_r = engine.rectify_pair(raw_l, raw_r)
            latest_rect_left = rect_l
            disp_px = engine.compute_disparity(rect_l, rect_r)
            gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

            person_ent, obj_ent, debug_mask = detector.detect(rect_l, disp_px)
            person_meas = (
                engine.measure_entity(person_ent, disp_px, gray_l, gray_r)
                if person_ent is not None
                else None
            )
            obj_meas = (
                engine.measure_entity(obj_ent, disp_px, gray_l, gray_r)
                if obj_ent is not None
                else None
            )

            pair_dist_cm = None
            if person_meas is not None and obj_meas is not None:
                pair_dist_cm = engine.euclidean_distance_cm(person_meas, obj_meas)

            elapsed = time.perf_counter() - t0
            fps_val, ms_val = fps_meter.update_from_duration(elapsed)

            vis_left = rect_l.copy()
            if person_meas is not None:
                draw_entity_measurement(vis_left, person_meas, (255, 175, 45), is_stereo=True)
            if obj_meas is not None:
                draw_entity_measurement(vis_left, obj_meas, (75, 240, 95), is_stereo=True)
            draw_pair_distance(vis_left, person_meas, obj_meas, pair_dist_cm)

            if ruler_pts:
                pts_3d = [engine.point_to_3d(px, py, disp_px) for (px, py) in ruler_pts]
                draw_ruler_segment(vis_left, ruler_pts, pts_3d)

            if detector.bg_status:
                draw_label_box(vis_left, [detector.bg_status], (16, 56), (0, 200, 255))
            if rect_warning:
                draw_label_box(vis_left, [rect_warning], (16, vis_left.shape[0] - 40), (40, 40, 255))

            disp_vis = engine.colorize_disparity(disp_px)
            pip_w, pip_h = 160, 120
            pip = cv2.resize(debug_mask, (pip_w, pip_h))
            cv2.rectangle(pip, (0, 0), (pip_w - 1, pip_h - 1), (180, 180, 180), 1)
            cv2.putText(pip, "Mask Mhs/Obj", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1)
            disp_vis[-pip_h - 10 : -10, -pip_w - 10 : -10] = pip

            combined = np.hstack([vis_left, disp_vis])
            info = (
                f"Stereo {engine.matcher_type.upper()} | f={calib.focal_px:.0f}px | "
                f"B={calib.baseline_cm:.2f}cm | [B]BG [K]Warna [X]Hapus [O/M]ROI"
            )
            draw_top_bar(combined, "STEREO VISION 3D MEASUREMENT", fps_val, ms_val, info)

            frame_count += 1
            if args.headless:
                if frame_count == min(35, args.max_frames) or (not saved_snapshot and frame_count >= args.max_frames):
                    args.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(args.snapshot_out), combined)
                    saved_snapshot = True
                if frame_count >= args.max_frames:
                    break
                continue

            cv2.imshow(win_name, combined)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("b"):
                delay = args.bg_delay if args.mode == "live" else 0.0
                detector.begin_background_capture(20, delay_sec=delay)
                print("[INFO] Memulai perekaman ulang background stereo.")
            elif key == ord("k"):
                pick_hsv_next_click = True
                print("[INFO] Klik kiri pada objek di panel kiri untuk menyimpan warna HSV.")
            elif key == ord("x"):
                detector.clear_object_color()
                print("[OK] Warna objek tersimpan dihapus; kembali ke deteksi kedalaman/terpisah.")
            elif key == ord("o"):
                roi = cv2.selectROI("Pilih Kotak Objek (ENTER untuk konfirmasi)", rect_l, fromCenter=False)
                cv2.destroyWindow("Pilih Kotak Objek (ENTER untuk konfirmasi)")
                if roi[2] > 10 and roi[3] > 10:
                    detector.set_manual_object_roi(rect_l, roi)
            elif key == ord("m"):
                roi = cv2.selectROI("Pilih Kotak Mahasiswa (ENTER untuk konfirmasi)", rect_l, fromCenter=False)
                cv2.destroyWindow("Pilih Kotak Mahasiswa (ENTER untuk konfirmasi)")
                if roi[2] > 10 and roi[3] > 10:
                    detector.set_manual_person_roi(rect_l, roi)
            elif key == ord("r"):
                detector.reset_manual_rois()
                ruler_pts.clear()
                print("[RESET] Pelacak ROI manual dan mistar 3D direset.")
            elif key == ord("g"):
                new_m = engine.toggle_matcher()
                print(f"[MATCHER] Beralih ke algoritma {new_m}")
            elif key in (ord("s"), ord("c")):
                args.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.snapshot_out), combined)
                print(f"[CAPTURE] Hasil stereo disimpan ke {args.snapshot_out}")
    finally:
        stream.release()
        if not args.headless:
            cv2.destroyAllWindows()

    print(f"[SELESAI] Rata-rata FPS Stereo ({engine.matcher_type.upper()}): {fps_meter.mean_fps:.1f} FPS")


if __name__ == "__main__":
    main()
