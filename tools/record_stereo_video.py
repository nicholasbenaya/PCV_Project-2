import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.camera_order import resolve_stereo_indices
from core.camera_stream import FPSMeter, StereoVideoStream, parse_source


def main() -> None:
    parser = argparse.ArgumentParser(description="Perekam video stereo sinkron kiri-kanan untuk demo lapangan.")
    parser.add_argument("--left", default=None, help="Indeks/URL kamera kiri (default: otomatis/tersimpan)")
    parser.add_argument("--right", default=None, help="Indeks/URL kamera kanan (default: otomatis/tersimpan)")
    parser.add_argument("--sbs", default=None, help="Indeks kamera stereo side-by-side tunggal (opsional)")
    parser.add_argument("--width", type=int, default=640, help="Lebar frame per kamera")
    parser.add_argument("--height", type=int, default=480, help="Tinggi frame per kamera")
    parser.add_argument("--fps", type=float, default=25.0, help="Target FPS file rekaman")
    parser.add_argument("--out-dir", type=Path, default=Path("data/recorded"), help="Folder simpan video")
    args = parser.parse_args()

    sbs_src = parse_source(args.sbs) if args.sbs is not None else None
    left_in, right_in = resolve_stereo_indices(args.left, args.right)
    print(f"[INFO] Perekam memakai kamera kiri={left_in}, kanan={right_in}")
    stream = StereoVideoStream(
        left_src=parse_source(left_in),
        right_src=parse_source(right_in),
        sbs_src=sbs_src,
        width=args.width,
        height=args.height,
        loop_video=False,
    )
    if not stream.is_opened():
        raise RuntimeError("Gagal membuka kamera kiri/kanan. Pastikan indeks kamera benar.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    left_path = args.out_dir / "video_left.mp4"
    right_path = args.out_dir / "video_right.mp4"
    writer_l = None
    writer_r = None
    recording = False
    saved_frames = 0
    fps_meter = FPSMeter()

    print("Kontrol: [B] Simpan foto background kosong | [R] Mulai/Stop Rekam | [Q/ESC] Keluar")
    try:
        while True:
            ok, frame_l, frame_r = stream.read()
            if not ok:
                break
            fps_val, _ = fps_meter.tick_frame()

            if recording and writer_l is not None and writer_r is not None:
                writer_l.write(frame_l)
                writer_r.write(frame_r)
                saved_frames += 1

            vis = np.hstack([frame_l, frame_r])
            status = f"REC ({saved_frames} frames)" if recording else "STANDBY"
            color = (0, 0, 255) if recording else (0, 220, 120)
            cv2.putText(
                vis,
                f"FPS: {fps_val:.1f} | Status: {status} | [B] BG Ref  [R] Rec/Stop  [Q] Quit",
                (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                color,
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Stereo Video Recorder (Left | Right)", vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("b"):
                cv2.imwrite(str(args.out_dir / "bg_left.png"), frame_l)
                cv2.imwrite(str(args.out_dir / "bg_right.png"), frame_r)
                print(f"[OK] Background referensi disimpan di {args.out_dir}")
            elif key == ord("r"):
                if not recording:
                    writer_l = cv2.VideoWriter(str(left_path), fourcc, args.fps, (args.width, args.height))
                    writer_r = cv2.VideoWriter(str(right_path), fourcc, args.fps, (args.width, args.height))
                    recording = True
                    saved_frames = 0
                    print("[REC] Perekaman dimulai...")
                else:
                    recording = False
                    writer_l.release()
                    writer_r.release()
                    print(f"[STOP] Tersimpan {saved_frames} frame ke {left_path} dan {right_path}")
    finally:
        if writer_l is not None:
            writer_l.release()
        if writer_r is not None:
            writer_r.release()
        stream.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
