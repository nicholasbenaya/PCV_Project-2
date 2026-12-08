import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.calibration_io import load_stereo_calibration
from core.camera_order import ensure_camera_order, resolve_stereo_indices
from core.camera_stream import FPSMeter, StereoVideoStream, parse_source
from core.detector import ClassicalSceneDetector, HSV_OBJECT_PRESETS, warp_entity
from core.hud_renderer import draw_entity_measurement, draw_label_box, draw_pair_distance, draw_top_bar
from core.monocular_depth import MonocularDepthEstimator
from core.stereo_depth import StereoDepthEngine


def find_matching_bg_right(bg_left_path: Path) -> Optional[Path]:
    if "left" not in bg_left_path.name:
        return None
    candidate = bg_left_path.with_name(bg_left_path.name.replace("left", "right"))
    if candidate != bg_left_path and candidate.exists():
        return candidate
    return None


def save_comparison_chart(records: List[Dict[str, Any]], chart_path: Path, has_gt: bool) -> None:
    if not records:
        return
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    frames = [r["frame"] for r in records]
    z_stereo = [r["stereo_z_obj_cm"] for r in records]
    z_single = [r["single_z_obj_cm"] for r in records]
    h_stereo = [r["stereo_h_obj_cm"] for r in records]
    h_single = [r["single_h_obj_cm"] for r in records]
    fps_stereo = [r["stereo_fps"] for r in records]
    fps_single = [r["single_fps"] for r in records]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=140)
    fig.patch.set_facecolor("#f8f9fb")

    ax0 = axes[0]
    if has_gt:
        ax0.plot(frames, [r["gt_z_obj_cm"] for r in records], "k--", lw=2.0, label="Ground Truth (Meteran)")
    ax0.plot(frames, z_stereo, color="#1b9e5a", lw=2.2, label="Stereo Kamera (Disparitas)")
    ax0.plot(frames, z_single, color="#d95f02", lw=2.0, label="Single Kamera (Triangle Sim.)")
    ax0.set_title("Perbandingan Estimasi Jarak Objek (Z)", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Frame Video")
    ax0.set_ylabel("Jarak dari Kamera (cm)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8.5)

    ax1 = axes[1]
    if has_gt:
        ax1.plot(frames, [r["gt_h_obj_cm"] for r in records], "k--", lw=2.0, label="Tinggi Asli")
    ax1.plot(frames, h_stereo, color="#1b9e5a", lw=2.2, label="Stereo Kamera")
    ax1.plot(frames, h_single, color="#d95f02", lw=2.0, label="Single Kamera")
    ax1.set_title("Stabilitas Pengukuran Tinggi Objek (H)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Frame Video")
    ax1.set_ylabel("Tinggi Terukur (cm)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2 = axes[2]
    mean_st_fps = float(np.mean(fps_stereo[3:])) if len(fps_stereo) > 3 else float(np.mean(fps_stereo))
    mean_mo_fps = float(np.mean(fps_single[3:])) if len(fps_single) > 3 else float(np.mean(fps_single))
    bars = ax2.bar(
        ["Stereo Kamera\n(2 Stream + SGBM)", "Single Kamera\n(1 Stream Monokular)"],
        [mean_st_fps, mean_mo_fps],
        color=["#1b9e5a", "#2b7bba"],
        width=0.52,
    )
    for bar, val in zip(bars, [mean_st_fps, mean_mo_fps]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(mean_mo_fps * 0.02, 2.0),
            f"{val:.1f} FPS",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.5,
        )
    ax2.set_ylim(0, max(mean_mo_fps, mean_st_fps) * 1.22)
    ax2.set_title("Perbandingan Kecepatan Pemrosesan (FPS)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Rata-rata Frames Per Second (FPS)")
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(chart_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="3. Komparasi Langsung Stereo Kamera vs Single Kamera (Akurasi & FPS)."
    )
    parser.add_argument("--mode", choices=["live", "video", "synthetic"], default="synthetic", help="Sumber uji")
    parser.add_argument("--left", default=None, help="Indeks kamera atau video kiri (default: otomatis/tersimpan)")
    parser.add_argument("--right", default=None, help="Indeks kamera atau video kanan (default: otomatis/tersimpan)")
    parser.add_argument("--sbs", default=None, help="Indeks/video side-by-side")
    parser.add_argument("--no-auto-order", action="store_true", help="Matikan pengecekan urutan kamera kiri/kanan otomatis")
    parser.add_argument("--bg-left", default=None, help="Foto background kosong kamera kiri")
    parser.add_argument("--calib", type=Path, default=Path("data/stereo_params.npz"), help="File parameter kalibrasi")
    parser.add_argument(
        "--ref-width-cm",
        type=float,
        default=20.0,
        help="Asumsi lebar referensi objek pada Single Kamera (default 20 cm untuk menguji deviasi ukuran/rotasi)",
    )
    parser.add_argument(
        "--ref-person-height-cm",
        type=float,
        default=None,
        help="Asumsi tinggi mahasiswa (cm) pada Single Kamera (default: 168.5 live/video, 82.0 synthetic)",
    )
    parser.add_argument("--gt-dist-cm", type=float, default=None, help="Jarak meteran asli objek (opsional)")
    parser.add_argument("--gt-height-cm", type=float, default=None, help="Tinggi meteran asli objek (opsional)")
    parser.add_argument(
        "--color",
        choices=list(HSV_OBJECT_PRESETS.keys()),
        default=None,
        help="Preset warna objek opsional (default: warna [K] tersimpan atau deteksi otomatis)",
    )
    parser.add_argument("--matcher", choices=["sgbm", "bm"], default="sgbm", help="Algoritma disparitas stereo")
    parser.add_argument("--max-range-cm", type=float, default=800.0, help="Batas jarak maksimum valid (cm)")
    parser.add_argument("--bg-delay", type=float, default=5.0, help="Jeda hitung mundur sebelum rekam background (detik)")
    parser.add_argument("--headless", action="store_true", help="Jalankan evaluasi otomatis tanpa jendela GUI")
    parser.add_argument("--max-frames", type=int, default=90, help="Jumlah frame evaluasi")
    parser.add_argument("--out-dir", type=Path, default=Path("results"), help="Folder keluaran grafik dan CSV")
    args = parser.parse_args()

    calib = load_stereo_calibration(args.calib)
    gt_frames_map: Dict[int, Dict[str, float]] = {}

    if args.mode == "synthetic":
        syn_dir = Path("data/synthetic")
        if not (syn_dir / "video_left.mp4").exists():
            from tools.generate_synthetic_demo import generate_synthetic_dataset

            generate_synthetic_dataset(syn_dir)
        left_in = str(syn_dir / "video_left.mp4")
        right_in = str(syn_dir / "video_right.mp4")
        bg_path = syn_dir / "bg_left.png"
        gt_json_path = syn_dir / "ground_truth.json"
        if gt_json_path.exists():
            gt_raw = json.loads(gt_json_path.read_text(encoding="utf-8"))
            for item in gt_raw.get("frames", []):
                gt_frames_map[int(item["frame"])] = item
    elif args.mode == "live":
        left_in, right_in = resolve_stereo_indices(args.left, args.right)
        bg_path = Path(args.bg_left) if args.bg_left else None
    else:
        left_in = args.left if args.left is not None else "1"
        right_in = args.right if args.right is not None else "2"
        bg_path = Path(args.bg_left) if args.bg_left else None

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
        raise RuntimeError("Gagal membuka sumber video/kamera untuk komparasi.")

    stereo_engine = StereoDepthEngine(calib, matcher_type=args.matcher, max_range_cm=args.max_range_cm)
    rect_warning = ""
    if args.mode == "live" and not args.no_auto_order:
        _, best_dy = ensure_camera_order(stream, stereo_engine)
        if best_dy > 3.0:
            rect_warning = f"Kalibrasi tidak cocok dengan posisi kamera (dy {best_dy:.0f} px): kalibrasi ulang"

    ref_person_h = (
        args.ref_person_height_cm
        if args.ref_person_height_cm is not None
        else (82.0 if args.mode == "synthetic" else 168.5)
    )
    mono_engine = MonocularDepthEstimator(
        calib, ref_object_width_cm=args.ref_width_cm, ref_person_height_cm=ref_person_h
    )

    stereo_detector = ClassicalSceneDetector(
        color_preset=args.color,
        focal_px=calib.focal_px,
        baseline_cm=calib.baseline_cm,
        max_range_cm=args.max_range_cm,
        load_saved_color=(args.mode != "synthetic"),
    )
    mono_detector = ClassicalSceneDetector(
        color_preset=args.color,
        load_saved_color=(args.mode != "synthetic"),
    )

    # Homografi untuk memindahkan kotak dari citra rektifikasi stereo ke citra undistort single kamera.
    rect_to_mono = mono_engine.new_K @ calib.R1.T @ np.linalg.inv(calib.P1[:, :3])

    bg_loaded = False
    if bg_path is not None and bg_path.exists():
        bg_raw_l = cv2.imread(str(bg_path))
        if bg_raw_l is not None:
            bg_rect_l = cv2.remap(bg_raw_l, calib.map1x, calib.map1y, cv2.INTER_LINEAR)
            bg_right_path = find_matching_bg_right(bg_path)
            stereo_bg_set = False
            if bg_right_path is not None:
                bg_raw_r = cv2.imread(str(bg_right_path))
                if bg_raw_r is not None:
                    bg_rect_r = cv2.remap(bg_raw_r, calib.map2x, calib.map2y, cv2.INTER_LINEAR)
                    bg_disp = stereo_engine.compute_disparity(bg_rect_l, bg_rect_r)
                    stereo_detector.set_background(bg_rect_l, bg_disp)
                    stereo_bg_set = True
            if not stereo_bg_set:
                stereo_detector.set_background(bg_rect_l)
            mono_detector.set_background(mono_engine.undistort(bg_raw_l))
            bg_loaded = True

    if not bg_loaded:
        delay = args.bg_delay if args.mode == "live" else 0.0
        stereo_detector.begin_background_capture(20, delay_sec=delay)
        mono_detector.begin_background_capture(20, delay_sec=delay)
        if args.mode == "video":
            print("[INFO] Tanpa --bg-left: 20 frame awal video direkam sebagai background.")
        elif args.mode == "live" and not args.headless:
            print(f"[INFO] Keluar dari jangkauan kamera (bawa objeknya juga) selama {delay:.1f} detik untuk merekam background otomatis.")

    stereo_fps = FPSMeter()
    mono_fps = FPSMeter()
    records: List[Dict[str, Any]] = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = args.out_dir / "3_stereo_vs_single_frame.png"
    # Pada mode interaktif (live/video), perekaman analisis baru aktif setelah pengguna menekan [C] saat kotak siap.
    recording_analysis = args.headless

    pick_hsv_next_click = False
    latest_rect_left: Optional[np.ndarray] = None

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal pick_hsv_next_click
        if event != cv2.EVENT_LBUTTONDOWN or not pick_hsv_next_click or latest_rect_left is None:
            return
        if x >= calib.image_size[0]:
            return
        lo, hi = stereo_detector.pick_object_hsv_at(latest_rect_left, x, y)
        mono_detector.hsv_range = (lo, hi)
        mono_detector.use_hsv_object = True
        pick_hsv_next_click = False
        print(f"[HSV PICKER] Warna objek disimpan: {lo} s/d {hi}")

    win_name = "3. Komparasi Stereo Kamera vs Single Kamera"
    if not args.headless:
        cv2.namedWindow(win_name)
        cv2.setMouseCallback(win_name, on_mouse)
        print(
            "Kontrol Komparasi:\n"
            "  [B] Rekam ulang background    [K] Klik objek untuk simpan warna HSV\n"
            "  [X] Hapus warna objek [K]     [O] Pilih kotak Objek   [M] Pilih kotak Mahasiswa\n"
            "  [C] Mulai/Stop Rekam Analisis (CSV + Grafik + Snapshot)   [R] Reset ROI   [Q] Keluar"
        )

    frame_idx = 0
    try:
        while True:
            ok, raw_l, raw_r = stream.read()
            if not ok or raw_l is None or raw_r is None:
                break

            t_st0 = time.perf_counter()
            rect_l, rect_r = stereo_engine.rectify_pair(raw_l, raw_r)
            latest_rect_left = rect_l
            disp_px = stereo_engine.compute_disparity(rect_l, rect_r)
            gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
            st_person_ent, st_obj_ent, _ = stereo_detector.detect(rect_l, disp_px)
            st_person = (
                stereo_engine.measure_entity(st_person_ent, disp_px, gray_l, gray_r)
                if st_person_ent is not None
                else None
            )
            st_obj = (
                stereo_engine.measure_entity(st_obj_ent, disp_px, gray_l, gray_r)
                if st_obj_ent is not None
                else None
            )
            st_pair_dist = (
                stereo_engine.euclidean_distance_cm(st_person, st_obj)
                if (st_person is not None and st_obj is not None)
                else None
            )
            st_dt = time.perf_counter() - t_st0
            st_fps_val, st_ms_val = stereo_fps.update_from_duration(st_dt)

            t_mo0 = time.perf_counter()
            undist_l = mono_engine.undistort(raw_l)
            mo_person_auto, mo_obj_auto, _ = mono_detector.detect(undist_l)
            # Single kamera memakai kotak yang sama dengan stereo supaya yang dibandingkan hanya metode pengukurannya.
            mo_person_ent = (
                warp_entity(st_person_ent, rect_to_mono, undist_l.shape[:2])
                if st_person_ent is not None
                else mo_person_auto
            )
            mo_obj_ent = (
                warp_entity(st_obj_ent, rect_to_mono, undist_l.shape[:2])
                if st_obj_ent is not None
                else mo_obj_auto
            )
            mo_person = mono_engine.measure_person(mo_person_ent) if mo_person_ent is not None else None
            mo_obj = mono_engine.measure_object(mo_obj_ent) if mo_obj_ent is not None else None
            mo_pair_dist = (
                mono_engine.euclidean_distance_cm(mo_person, mo_obj)
                if (mo_person is not None and mo_obj is not None)
                else None
            )
            mo_dt = time.perf_counter() - t_mo0
            mo_fps_val, mo_ms_val = mono_fps.update_from_duration(mo_dt)

            vis_st = rect_l.copy()
            if st_person is not None:
                draw_entity_measurement(vis_st, st_person, (255, 175, 45), is_stereo=True)
            if st_obj is not None:
                draw_entity_measurement(vis_st, st_obj, (75, 240, 95), is_stereo=True)
            draw_pair_distance(vis_st, st_person, st_obj, st_pair_dist)
            if stereo_detector.bg_status:
                draw_label_box(vis_st, [stereo_detector.bg_status], (16, 56), (0, 200, 255))
            if rect_warning:
                draw_label_box(vis_st, [rect_warning], (16, vis_st.shape[0] - 40), (40, 40, 255))
            rec_tag = f"REC({len(records)})" if recording_analysis else "STANDBY [C]:Rekam"
            draw_top_bar(vis_st, "STEREO KAMERA", st_fps_val, st_ms_val, f"B={calib.baseline_cm:.1f}cm | {rec_tag}")

            vis_mo = undist_l.copy()
            if mo_person is not None:
                draw_entity_measurement(vis_mo, mo_person, (255, 175, 45), is_stereo=False)
            if mo_obj is not None:
                draw_entity_measurement(vis_mo, mo_obj, (65, 160, 255), is_stereo=False)
            draw_pair_distance(vis_mo, mo_person, mo_obj, mo_pair_dist)
            draw_top_bar(
                vis_mo,
                "SINGLE KAMERA",
                mo_fps_val,
                mo_ms_val,
                f"W_ref={mono_engine.ref_object_width_cm:.1f}cm | [B]BG [K]Warna [O/M]ROI [C]Rekam",
            )

            gt_info = gt_frames_map.get(frame_idx % max(len(gt_frames_map), 1)) if gt_frames_map else None
            gt_z = gt_info["z_obj_cm"] if gt_info else args.gt_dist_cm
            gt_h = gt_info["h_obj_cm"] if gt_info else args.gt_height_cm

            if st_obj is not None and mo_obj is not None:
                row: Dict[str, Any] = {
                    "frame": len(records),
                    "stereo_z_obj_cm": round(st_obj.distance_z_cm, 3),
                    "single_z_obj_cm": round(mo_obj.distance_z_cm, 3),
                    "stereo_w_obj_cm": round(st_obj.width_cm, 3),
                    "single_w_obj_cm": round(mo_obj.width_cm, 3),
                    "stereo_h_obj_cm": round(st_obj.height_cm, 3),
                    "single_h_obj_cm": round(mo_obj.height_cm, 3),
                    "stereo_dist_obj_mhs_cm": round(st_pair_dist, 3) if st_pair_dist is not None else 0.0,
                    "single_dist_obj_mhs_cm": round(mo_pair_dist, 3) if mo_pair_dist is not None else 0.0,
                    "stereo_fps": round(st_fps_val, 2),
                    "single_fps": round(mo_fps_val, 2),
                }
                if gt_z is not None:
                    err_st = abs(st_obj.distance_z_cm - gt_z)
                    err_mo = abs(mo_obj.distance_z_cm - gt_z)
                    row["gt_z_obj_cm"] = round(gt_z, 3)
                    row["stereo_abs_err_z_cm"] = round(err_st, 3)
                    row["single_abs_err_z_cm"] = round(err_mo, 3)
                    draw_label_box(
                        vis_st,
                        [f"GT Z: {gt_z:.1f} cm | Error Stereo: {err_st:.2f} cm"],
                        (12, vis_st.shape[0] - 36),
                        (75, 240, 95),
                    )
                    draw_label_box(
                        vis_mo,
                        [f"GT Z: {gt_z:.1f} cm | Error Single: {err_mo:.2f} cm"],
                        (12, vis_mo.shape[0] - 36),
                        (65, 140, 255),
                    )
                if gt_h is not None:
                    row["gt_h_obj_cm"] = round(gt_h, 3)
                    row["stereo_abs_err_h_cm"] = round(abs(st_obj.height_cm - gt_h), 3)
                    row["single_abs_err_h_cm"] = round(abs(mo_obj.height_cm - gt_h), 3)
                if recording_analysis:
                    records.append(row)

            board = np.hstack([vis_st, vis_mo])
            if args.headless and frame_idx == min(68, args.max_frames - 1):
                cv2.imwrite(str(snapshot_path), board)

            frame_idx += 1
            if args.headless:
                if frame_idx >= args.max_frames:
                    break
                continue

            cv2.imshow(win_name, board)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("b"):
                delay = args.bg_delay if args.mode == "live" else 0.0
                stereo_detector.begin_background_capture(20, delay_sec=delay)
                mono_detector.begin_background_capture(20, delay_sec=delay)
                print("[INFO] Memulai perekaman ulang background stereo dan single kamera.")
            elif key == ord("k"):
                pick_hsv_next_click = True
                print("[INFO] Klik kiri pada objek di panel Stereo untuk menyimpan warna HSV.")
            elif key == ord("x"):
                stereo_detector.clear_object_color()
                mono_detector.clear_object_color()
                print("[OK] Warna objek tersimpan dihapus.")
            elif key == ord("o"):
                roi = cv2.selectROI("Pilih Kotak Objek (ENTER untuk konfirmasi)", rect_l, fromCenter=False)
                cv2.destroyWindow("Pilih Kotak Objek (ENTER untuk konfirmasi)")
                if roi[2] > 10 and roi[3] > 10:
                    stereo_detector.set_manual_object_roi(rect_l, roi)
            elif key == ord("m"):
                roi = cv2.selectROI("Pilih Kotak Mahasiswa (ENTER untuk konfirmasi)", rect_l, fromCenter=False)
                cv2.destroyWindow("Pilih Kotak Mahasiswa (ENTER untuk konfirmasi)")
                if roi[2] > 10 and roi[3] > 10:
                    stereo_detector.set_manual_person_roi(rect_l, roi)
            elif key == ord("c"):
                recording_analysis = not recording_analysis
                if recording_analysis:
                    records.clear()
                    cv2.imwrite(str(snapshot_path), board)
                    print("[REC ANALISIS] Mulai merekam metrik bersih (tekan [C] lagi untuk berhenti & simpan).")
                else:
                    cv2.imwrite(str(snapshot_path), board)
                    print(f"[STOP ANALISIS] Terkumpul {len(records)} frame bersih. Tekan [Q] untuk menulis CSV & grafik.")
            elif key == ord("r"):
                stereo_detector.reset_manual_rois()
                mono_detector.reset_manual_rois()
            elif key == ord("s"):
                cv2.imwrite(str(snapshot_path), board)
                print(f"[SNAPSHOT] Disimpan ke {snapshot_path}")
    finally:
        stream.release()
        if not args.headless:
            cv2.destroyAllWindows()

    if records:
        csv_path = args.out_dir / "comparison_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

        has_gt = "gt_z_obj_cm" in records[0]
        chart_path = args.out_dir / "3_comparison_chart.png"
        save_comparison_chart(records, chart_path, has_gt=has_gt)

        print(f"[OK] CSV metrik tersimpan di: {csv_path}")
        print(f"[OK] Grafik komparasi tersimpan di: {chart_path}")
        print(
            f"[RINGKASAN FPS] Stereo Kamera: {stereo_fps.mean_fps:.1f} FPS | "
            f"Single Kamera: {mono_fps.mean_fps:.1f} FPS"
        )
        if has_gt:
            mae_z_st = float(np.mean([r["stereo_abs_err_z_cm"] for r in records]))
            mae_z_mo = float(np.mean([r["single_abs_err_z_cm"] for r in records]))
            mae_h_st = float(np.mean([r["stereo_abs_err_h_cm"] for r in records]))
            mae_h_mo = float(np.mean([r["single_abs_err_h_cm"] for r in records]))
            print(
                f"[RINGKASAN AKURASI JARAK Z] MAE Stereo: {mae_z_st:.2f} cm vs MAE Single: {mae_z_mo:.2f} cm\n"
                f"[RINGKASAN AKURASI TINGGI H] MAE Stereo: {mae_h_st:.2f} cm vs MAE Single: {mae_h_mo:.2f} cm"
            )


if __name__ == "__main__":
    main()
