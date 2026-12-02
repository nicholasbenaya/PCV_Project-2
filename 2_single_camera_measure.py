import argparse
import time
from pathlib import Path

import cv2

from core.calibration_io import load_stereo_calibration
from core.camera_stream import FPSMeter, open_capture, parse_source
from core.detector import ClassicalSceneDetector, HSV_OBJECT_PRESETS
from core.hud_renderer import draw_entity_measurement, draw_pair_distance, draw_top_bar
from core.monocular_depth import MonocularDepthEstimator


def main() -> None:
    parser = argparse.ArgumentParser(
        description="2 & 3. Pengukuran Jarak & Dimensi dengan Single Kamera (Monokular) + FPS."
    )
    parser.add_argument("--mode", choices=["live", "video", "synthetic"], default="live", help="Mode sumber video")
    parser.add_argument("--source", default="0", help="Indeks kamera tunggal atau path file video")
    parser.add_argument("--bg", default=None, help="Path foto background kosong kamera tunggal (opsional)")
    parser.add_argument("--calib", type=Path, default=Path("data/stereo_params.npz"), help="File intrinsik kamera")
    parser.add_argument(
        "--ref-width-cm",
        type=float,
        default=18.0,
        help="Asumsi lebar referensi objek (cm) untuk rumus kemiripan segitiga single kamera",
    )
    parser.add_argument(
        "--ref-person-height-cm",
        type=float,
        default=82.0,
        help="Asumsi tinggi siluet mahasiswa di frame (cm) untuk single kamera",
    )
    parser.add_argument("--color", choices=list(HSV_OBJECT_PRESETS.keys()), default="hijau", help="Preset warna objek")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa GUI")
    parser.add_argument("--max-frames", type=int, default=90, help="Batas frame pada mode headless")
    parser.add_argument(
        "--snapshot-out",
        type=Path,
        default=Path("results/2_single_camera_demo.png"),
        help="Lokasi simpan screenshot single kamera",
    )
    args = parser.parse_args()

    calib = load_stereo_calibration(args.calib)
    if args.mode == "synthetic":
        syn_dir = Path("data/synthetic")
        src = str(syn_dir / "video_left.mp4")
        bg_path = syn_dir / "bg_left.png"
    else:
        src = args.source
        bg_path = Path(args.bg) if args.bg else None

    cap = open_capture(parse_source(src), calib.image_size[0], calib.image_size[1])
    if not cap.isOpened():
        raise RuntimeError(f"Kamera/video tunggal tidak dapat dibuka: {src}")

    mono = MonocularDepthEstimator(
        calib,
        ref_object_width_cm=args.ref_width_cm,
        ref_person_height_cm=args.ref_person_height_cm,
    )
    detector = ClassicalSceneDetector(color_preset=args.color)
    fps_meter = FPSMeter()

    if bg_path is not None and bg_path.exists():
        bg_raw = cv2.imread(str(bg_path))
        if bg_raw is not None:
            detector.set_background(mono.undistort(bg_raw))

    is_file = isinstance(parse_source(src), str)
    frame_count = 0
    try:
        while True:
            t0 = time.perf_counter()
            ok, raw = cap.read()
            if not ok or raw is None:
                if is_file and not args.headless:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, raw = cap.read()
                if not ok or raw is None:
                    break

            if (raw.shape[1], raw.shape[0]) != calib.image_size:
                raw = cv2.resize(raw, calib.image_size)

            undist = mono.undistort(raw)
            person_ent, obj_ent, _ = detector.detect(undist)
            person_meas = mono.measure_person(person_ent) if person_ent is not None else None
            obj_meas = mono.measure_object(obj_ent) if obj_ent is not None else None

            pair_dist = None
            if person_meas is not None and obj_meas is not None:
                pair_dist = mono.euclidean_distance_cm(person_meas, obj_meas)

            elapsed = time.perf_counter() - t0
            fps_val, ms_val = fps_meter.update_from_duration(elapsed)

            vis = undist.copy()
            if person_meas is not None:
                draw_entity_measurement(vis, person_meas, (255, 175, 45), is_stereo=False)
            if obj_meas is not None:
                draw_entity_measurement(vis, obj_meas, (70, 185, 255), is_stereo=False)
            draw_pair_distance(vis, person_meas, obj_meas, pair_dist)

            draw_top_bar(
                vis,
                "SINGLE CAMERA (MONOCULAR)",
                fps_val,
                ms_val,
                f"W_ref={mono.ref_object_width_cm:.1f}cm | [B]BG [O/M]ROI [+/-]W_ref [R]Reset",
            )

            frame_count += 1
            if args.headless:
                if frame_count == min(65, args.max_frames):
                    args.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(args.snapshot_out), vis)
                if frame_count >= args.max_frames:
                    break
                continue

            cv2.imshow("2. Single Kamera (Triangle Similarity) + FPS", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("b"):
                detector.set_background(undist)
                print("[OK] Background referensi single kamera diperbarui.")
            elif key == ord("o"):
                roi = cv2.selectROI("Pilih Kotak Objek (ENTER untuk konfirmasi)", undist, fromCenter=False)
                cv2.destroyWindow("Pilih Kotak Objek (ENTER untuk konfirmasi)")
                if roi[2] > 10 and roi[3] > 10:
                    detector.set_manual_object_roi(undist, roi)
            elif key == ord("m"):
                roi = cv2.selectROI("Pilih Kotak Mahasiswa (ENTER untuk konfirmasi)", undist, fromCenter=False)
                cv2.destroyWindow("Pilih Kotak Mahasiswa (ENTER untuk konfirmasi)")
                if roi[2] > 10 and roi[3] > 10:
                    detector.set_manual_person_roi(undist, roi)
            elif key == ord("r"):
                detector.reset_manual_rois()
                print("[RESET] Kotak ROI manual direset.")
            elif key in (ord("s"), ord("c")):
                args.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.snapshot_out), vis)
                print(f"[CAPTURE] Hasil single kamera disimpan ke {args.snapshot_out}")
            elif key in (ord("+"), ord("=")):
                mono.ref_object_width_cm += 1.0
            elif key == ord("-"):
                mono.ref_object_width_cm = max(2.0, mono.ref_object_width_cm - 1.0)
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    print(f"[SELESAI] Rata-rata FPS Single Kamera: {fps_meter.mean_fps:.1f} FPS")


if __name__ == "__main__":
    main()
