import argparse
from pathlib import Path

import cv2
import numpy as np


def build_chessboard_image(
    inner_cols: int = 9,
    inner_rows: int = 6,
    square_px: int = 110,
    margin_px: int = 90,
    square_mm: float = 25.0,
) -> np.ndarray:
    num_cols = inner_cols + 1
    num_rows = inner_rows + 1
    board_w = num_cols * square_px
    board_h = num_rows * square_px
    canvas_w = board_w + 2 * margin_px
    canvas_h = board_h + 2 * margin_px + 50

    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)
    for r in range(num_rows):
        for c in range(num_cols):
            if (r + c) % 2 == 0:
                x0 = margin_px + c * square_px
                y0 = margin_px + r * square_px
                canvas[y0 : y0 + square_px, x0 : x0 + square_px] = (0, 0, 0)

    cv2.rectangle(
        canvas,
        (margin_px - 2, margin_px - 2),
        (margin_px + board_w + 1, margin_px + board_h + 1),
        (60, 60, 60),
        2,
    )
    caption = (
        f"Kalibrasi Stereo PCV | Inner Corners: {inner_cols}x{inner_rows} | "
        f"Kotak Cetak Referensi: {square_mm:.1f} mm (Ukur ulang dengan penggaris setelah dicetak)"
    )
    cv2.putText(
        canvas,
        caption,
        (margin_px, canvas_h - 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (40, 40, 40),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Generator pola papan catur untuk kalibrasi kamera.")
    parser.add_argument("--cols", type=int, default=9, help="Jumlah titik sudut dalam horizontal (default: 9)")
    parser.add_argument("--rows", type=int, default=6, help="Jumlah titik sudut dalam vertikal (default: 6)")
    parser.add_argument("--square-mm", type=float, default=25.0, help="Target ukuran sisi kotak saat dicetak (mm)")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("assets/chessboard_9x6.png"),
        help="Lokasi file PNG keluaran",
    )
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    img = build_chessboard_image(args.cols, args.rows, square_mm=args.square_mm)
    cv2.imwrite(str(args.out), img)
    print(f"[OK] Papan catur {args.cols}x{args.rows} tersimpan di: {args.out}")


if __name__ == "__main__":
    main()
