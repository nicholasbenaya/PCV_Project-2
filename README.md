# Praktikum Pengolahan Citra dan Visi Komputer (PCV) - Project 2: Stereo Vision vs Single Camera Measurement

Implementasi sistem pengukuran jarak kedalaman ($Z$), dimensi fisik objek (tinggi, panjang/lebar, rentang ketebalan), serta jarak ruang 3D antara objek dan individu (mahasiswa) pada video menggunakan **Stereo Vision** dan **Single Camera**. Seluruh pemrosesan dibangun murni menggunakan **OpenCV (`cv2`) dan NumPy** tanpa model *deep learning* atau detektor terlatih (*No YOLO, No MediaPipe, No Haar Cascade XML*).

## Cakupan Spesifikasi Tugas

1. **0. Kalibrasi Stereo Kamera (Papan Catur)**: Ekstraksi sudut dalam sub-piksel (`findChessboardCorners` + `cornerSubPix`), kalibrasi intrinsik masing-masing lensa, kalibrasi ekstrinsik pasangan kamera (`stereoCalibrate`), serta rektifikasi epipolar (`stereoRectify`) hingga baris piksel kamera kiri dan kanan sejajar horizontal.
2. **1. Menghitung Jarak, Tinggi, Panjang/Lebar Objek dengan Individu (Mahasiswa) dalam Video**: Segmentasi otomatis siluet mahasiswa dan objek berbasis fusi *background subtraction* median (BGR + Lab dengan kompensasi *gain* eksposur), validasi kedalaman disparitas stereo (*depth gating*), warna objek tersimpan HSV (`[K]` / `[X]`), pemisahan objek yang dipegang di depan badan, serta pelacak manual *Lucas-Kanade Optical Flow* (`[O]` / `[M]`), dilanjutkan triangulasi koordinat 3D $(X, Y, Z)$ dalam satuan sentimeter (`cm`).
3. **2. Menampilkan FPS**: Perhitungan *Frames Per Second* terhaluskan EMA beserta waktu komputasi per *frame* (`ms`) secara langsung pada panel atas video.
4. **3. Membandingkan dengan Single Kamera**: Evaluasi berdampingan antara metode *Stereo Vision* (berbasis disparitas dua kamera tanpa asumsi ukuran objek) dan *Single Camera* (berbasis *Triangle Similarity* dengan asumsi lebar referensi objek $W_{\text{ref}}$), baik dari sisi akurasi terhadap ukuran asli maupun kecepatan FPS.

---

## Struktur Direktori

```text
PCV_Project-2/
├── assets/
│   └── chessboard_9x6.png                # Pola papan catur 9x6 inner corners siap cetak (A4)
├── core/
│   ├── calibration_io.py                 # Penyimpanan & pemuatan matriks K1, D1, K2, D2, R, T, P1, P2, Q
│   ├── camera_stream.py                  # Pembaca 2 webcam USB/IP, 2 file video, atau kamera side-by-side + FPSMeter
│   ├── detector.py                       # Detektor otomatis Mahasiswa + Objek (depth gating, kompensasi gain, HSV [K], LK ROI)
│   ├── stereo_depth.py                   # Rektifikasi, StereoSGBM/StereoBM, pencocokan template epipolar, & proyeksi 3D
│   ├── monocular_depth.py                # Estimasi jarak & ukuran Single Kamera berbasis Triangle Similarity
│   └── hud_renderer.py                   # Overlay kotak ukur, garis jarak 3D Objek-Mahasiswa, mistar 3D, & badge FPS
├── data/
│   ├── stereo_params.npz                 # Parameter hasil kalibrasi stereo aktif
│   └── stereo_params_summary.json        # Ringkasan focal length, baseline, dan galat RMS reprojection
├── results/
│   ├── 0_epipolar_rectification.png      # Bukti kesejajaran garis epipolar sebelum vs sesudah rektifikasi
│   ├── 1_stereo_measurement_demo.png     # Tangkapan layar pengukuran 3D stereo + peta disparitas + FPS
│   ├── 2_single_camera_demo.png          # Tangkapan layar pengukuran single kamera + FPS
│   ├── 3_stereo_vs_single_frame.png      # Komparasi visual langsung Stereo vs Single Kamera
│   ├── 3_comparison_chart.png            # Grafik perbandingan estimasi jarak, tinggi objek, dan rata-rata FPS
│   └── comparison_metrics.csv            # Log kuantitatif per frame untuk analisis laporan
├── tools/
│   ├── generate_chessboard.py            # Pembuat gambar papan catur kalibrasi resolusi tinggi
│   ├── generate_synthetic_demo.py        # Simulator kamera stereo 3D berdistorsi lensa untuk uji tanpa 2 webcam
│   └── record_stereo_video.py            # Perekam video sinkron kiri & kanan untuk pengambilan data lapangan
├── 0_stereo_calibration.py               # Program utama Tahap 0: Kalibrasi Stereo Papan Catur
├── 1_stereo_measure.py                   # Program utama Tahap 1 & 2: Pengukuran Video Stereo + FPS
├── 2_single_camera_measure.py            # Program utama Tahap 2 & 3: Pengukuran Video Single Kamera + FPS
├── 3_compare_stereo_vs_single.py         # Program utama Tahap 3: Benchmark Stereo vs Single Kamera
└── requirements.txt
```

---

## Formulasi Matematis

### 1. Triangulasi Kedalaman dan Dimensi pada Stereo Kamera
Setelah citra kiri dan kanan direktifikasi menggunakan peta `initUndistortRectifyMap`, titik objek yang sama memiliki koordinat vertikal identik ($v_L = v_R$) dan selisih posisi horizontal atau disparitas $d = u_L - u_R$ (piksel). Dengan panjang fokus ter-rektifikasi $f = P_1(0,0)$ dan jarak antar pusat optik kamera (*baseline*) $B = \|T\|$ dalam `cm`, kedalaman objek dihitung melalui:

$$Z = \frac{f \cdot B}{d}$$

Dari nilai $Z$ tersebut, lebar/panjang tampak ($W$), tinggi fisik ($H$), serta posisi pusat massa 3D $(X, Y, Z)$ diperoleh tanpa memerlukan ukuran referensi objek terlebih dahulu:

$$W = \frac{w_{\text{px}} \cdot Z}{f}, \qquad H = \frac{h_{\text{px}} \cdot Z}{f}, \qquad X = \frac{(u_c - c_x) \cdot Z}{f}, \qquad Y = \frac{(v_c - c_y) \cdot Z}{f}$$

Jarak ruang 3D antara objek dan mahasiswa dihitung menggunakan jarak Euclidean pada koordinat kamera:

$$D_{\text{3D}} = \sqrt{(X_{\text{obj}} - X_{\text{mhs}})^2 + (Y_{\text{obj}} - Y_{\text{mhs}})^2 + (Z_{\text{obj}} - Z_{\text{mhs}})^2}$$

### 2. Estimasi Jarak pada Single Kamera (Triangle Similarity)
Kamera tunggal kehilangan informasi disparitas binokular, sehingga kedalaman harus diestimasi memakai asumsi lebar fisik referensi objek $W_{\text{ref}}$ yang diketahui sebelumnya:

$$Z_{\text{mono}} = \frac{f_x \cdot W_{\text{ref}}}{w_{\text{px}}}, \qquad H_{\text{mono}} = \frac{h_{\text{px}} \cdot Z_{\text{mono}}}{f_y}$$

Apabila ukuran objek sebenarnya berbeda dari $W_{\text{ref}}$, atau objek berputar sebesar sudut *yaw* $\theta$ sehingga lebar proyeksinya menyempit menjadi $w_{\text{px}} \cos\theta$, maka estimasi $Z_{\text{mono}}$ dan $H_{\text{mono}}$ pada kamera tunggal langsung meleset secara proporsional.

---

## Hasil Pengujian dan Komparasi

### Tahap 0: Verifikasi Rektifikasi Epipolar Papan Catur
Kalibrasi papan catur ($9 \times 6$ sudut dalam) menghasilkan matriks intrinsik, ekstrinsik, dan rektifikasi epipolar. Nilai detail *RMS reprojection error*, *focal length* ter-rektifikasi, dan panjang *baseline* terukur dari kalibrasi aktif tersimpan di `data/stereo_params_summary.json`.

![Verifikasi Garis Epipolar](results/0_epipolar_rectification.png)

### Tahap 1 & 2: Pengukuran Objek dan Mahasiswa pada Video Stereo + FPS
Panel kiri menampilkan jarak kamera ke mahasiswa, jarak kamera ke objek, dimensi fisik objek dan mahasiswa, jarak 3D antara objek dengan mahasiswa, serta penghitung FPS. Panel kanan menampilkan peta disparitas `StereoSGBM` beserta jendela PiP masker segmentasi klasik.

![Hasil Pengukuran Stereo](results/1_stereo_measurement_demo.png)

### Tahap 3: Perbandingan Stereo Kamera vs Single Kamera
Pengujian dilakukan pada sekuens video 90 frame di mana objek berukuran asli $24.0 \times 32.0\text{ cm}$ bergerak maju-mundur ($Z \in [115, 151]\text{ cm}$) dan mengalami rotasi *yaw* hingga $32^\circ$, sementara kamera tunggal diberi asumsi referensi $W_{\text{ref}} = 20.0\text{ cm}$.

![Frame Komparasi Stereo vs Single](results/3_stereo_vs_single_frame.png)

![Grafik Komparasi](results/3_comparison_chart.png)

| Aspek Pembanding | Stereo Kamera (2 Kamera) | Single Kamera (1 Kamera) |
| :--- | :--- | :--- |
| Prinsip Kedalaman | Disparitas binokular $Z = (f \cdot B) / d$ | Kemiripan segitiga $Z = (f_x \cdot W_{\text{ref}}) / w_{\text{px}}$ |
| Kebutuhan Ukuran Referensi Awal | Tidak perlu (mengukur objek berukuran bebas) | Wajib tahu ukuran asli salah satu sisi objek |
| Ketahanan terhadap Rotasi Objek | Stabil karena kedalaman dihitung dari pergeseran paralaks | Rentan meleset saat lebar piksel menyempit akibat objek miring |
| Galat Rata-Rata Jarak Objek (MAE $Z$) | `0.52 cm` | `26.25 cm` |
| Galat Rata-Rata Tinggi Objek (MAE $H$) | `1.65 cm` | `5.11 cm` |
| Rata-Rata Kecepatan (FPS Benchmark) | `10.8 - 12.0 FPS` (`StereoSGBM`) | `34.3 - 45.3 FPS` |
| Kompleksitas Persiapan | Perlu kalibrasi papan catur stereo & dudukan kamera kaku | Praktis, cukup kalibrasi intrinsik 1 lensa |

---

## Instalasi

Pastikan Python 3.10+ terpasang, lalu instal dependensi pada *virtual environment*:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## Panduan Langkah Demo (Live Kelas maupun Rekaman Video)

### Opsi A: Uji Cepat Simulasi (Tanpa Perlu 2 Webcam Fisik)
Gunakan mode `synthetic` untuk mengetes keempat skrip secara berurutan di laptop sebelum memasang kamera fisik:

```bash
python tools/generate_synthetic_demo.py
python 0_stereo_calibration.py --mode synthetic --show
python 1_stereo_measure.py --mode synthetic
python 2_single_camera_measure.py --mode synthetic
python 3_compare_stereo_vs_single.py --mode synthetic
```

### Opsi B: Demo Menggunakan 2 Kamera Fisik (Urutan Kamera Otomatis)

1. **Persiapan Dudukan Stereo & Papan Catur**
   - Cetak file `assets/chessboard_9x6.png` di kertas A4 dan tempel pada papan atau kardus rata yang kaku.
   - Pasang 2 webcam sejajar menghadap arah yang sama. Rekatkan agar posisi kedua kamera tidak bergeser lagi setelah kalibrasi.
   - Pada mode *live*, program mengecek urutan kamera kiri/kanan otomatis menggunakan pencocokan fitur ORB epipolar, menukarnya bila indeks Windows bergeser, dan menyimpan hasilnya ke `data/camera_order.json` (gunakan `--no-auto-order` jika ingin menonaktifkannya).

2. **Langkah 0: Jalankan Kalibrasi Stereo Papan Catur**
   ```bash
   python 0_stereo_calibration.py --mode live --cols 9 --rows 6 --square-cm 2.5
   ```
   - Arahkan papan catur agar seluruh sudut terdeteksi di kedua kamera secara bersamaan (indikator berubah hijau `CHESSBOARD LOCKED`). Pada deteksi pertama, urutan kamera kiri/kanan juga diverifikasi otomatis.
   - Tekan `[SPASI]` (atau `[A]` untuk *auto-capture* tiap 2 detik) sambil memvariasikan jarak dan kemiringan papan hingga terkumpul 15 sampai 25 pasang foto.
   - Tekan `[C]` untuk menghitung matriks kalibrasi dan menyimpan `data/stereo_params.npz` beserta `data/stereo_params_summary.json`. Tekan `[Q]` untuk menutup.

3. **Perbaiki Skala (Baseline)**
   Semua pengukuran jarak dan ukuran (`cm`) berbanding lurus dengan ukuran kotak papan catur (`--square-cm`). Jika hasil jarak atau `baseline_cm` di `data/stereo_params_summary.json` tidak sesuai jarak fisik antar lensa, perbaiki skala tanpa perlu memotret ulang:
   - Ukur bentang panjang **8 kotak sekaligus** pada papan catur dengan penggaris (dalam `cm`), lalu bagi `8` untuk memperoleh nilai `--square-cm` yang presisi.
   - Hitung ulang parameter kalibrasi dari foto yang sudah tersimpan:
     ```bash
     python 0_stereo_calibration.py --mode folder --capture-dir data/raw_captures --cols 9 --rows 6 --square-cm <HASIL_BAGI_8> --expected-baseline-cm 10
     ```
   - Program akan membandingkan `baseline_cm` hasil kalibrasi dengan `--expected-baseline-cm` dan memberi peringatan jika selisihnya lebih dari 8%.

   **Kalibrasi v2 (`kalibrasi-v2`)**
   - **Kalibrasi stereo gabungan**: Menggunakan `cv2.stereoCalibrateExtended` dengan `CALIB_SAME_FOCAL_LENGTH` agar panjang fokus kamera kiri-kanan konsisten sehingga arah baseline ($T_z$) dan pusat rektifikasi (`cx`) tetap stabil. Gunakan `--no-same-focal` jika memakai dua kamera dengan lensa berbeda.
   - **Penolakan pasangan *outlier* otomatis**: Pasangan foto dengan error proyeksi ulang jauh di atas median otomatis dibuang hingga 3 iterasi (min. tersisa 8 pasang). Nonaktifkan dengan `--no-reject` bila diperlukan.
   - **Gerbang ketenangan (*stillness gate*)**: Pada mode `live`, `[SPASI]` menunggu papan benar-benar diam selama 5 frame berurutan sebelum menyimpan, dan `[A]` hanya merekam pose baru yang sudah diam (`Dekatkan papan (50-90 cm)` muncul jika papan terlalu jauh).
   - **Laporan kualitas**: Setelah kalibrasi, program menilai RMS stereo, rasio translasi $T_y$ / $T_z$, pergeseran pusat rektifikasi, dan kesesuaian baseline, lalu mencetak `KUALITAS KALIBRASI: BAGUS` atau `PERLU ULANG` beserta detailnya di `*_summary.json`.
   - **Kalibrasi ulang foto yang sudah ada** di `data/raw_captures`:
     ```bash
     python 0_stereo_calibration.py --mode folder --cols 9 --rows 6 --square-cm 2.5
     ```

4. **Cara Kerja Deteksi Otomatis & Langkah 1 & 2: Pengukuran Video Stereo + FPS**
   - Jalankan program stereo:
     ```bash
     python 1_stereo_measure.py --mode live
     ```
   - Pada awal mode *live*, program menghitung mundur **5 detik** (`--bg-delay`) lalu merekam **20 frame background median** beserta peta disparitas latar secara otomatis. Menjauh lebih dari 1 m dari kamera dan tetap diam saat hitung mundur agar background terekam bersih (perekaman otomatis ditunda bila masih ada gerakan atau objek `< 1 m`).
   - Validasi kedalaman stereo membuang perubahan bayangan/cahaya lantai pada kedalaman latar, memperbaiki area "hantu" bila sebelumnya sempat tertutup badan melalui perbandingan kedalaman, memulihkan pakaian gelap yang lebih dekat daripada latar, mengenali **Mahasiswa** (tinggi metrik $\ge 45\text{ cm}$), dan mendeteksi **Objek** dengan prioritas: ROI manual (`[O]`) > warna HSV tersimpan (`[K]`) > objek dipegang di depan badan ($\ge 15\text{ cm}$ lebih dekat) > komponen terpisah ($3\text{ s/d }120\text{ cm}$).
   - Untuk memakai video rekaman sebagai cadangan:
     ```bash
     python tools/record_stereo_video.py --out-dir data/recorded
     python 1_stereo_measure.py --mode video --left data/recorded/video_left.mp4 --right data/recorded/video_right.mp4 --bg-left data/recorded/bg_left.png
     ```
   - **Kontrol `1_stereo_measure.py`**:
     - `[B]`: Rekam ulang background (jeda 5 detik, menjauh > 1 m dan diam + 20 frame median).
     - `[K]`: Klik kiri objek pada panel kiri untuk mengunci dan menyimpan warna HSV objek ke `data/object_color.json` (otomatis dipakai di program 1, 2, dan 3).
     - `[X]`: Hapus warna objek tersimpan agar kembali ke deteksi kedalaman/komponen terpisah.
     - `[O]` / `[M]`: Cadangan manual pilih kotak ROI **Objek** / **Mahasiswa** (dilacak *Lucas-Kanade Optical Flow*).
     - `[R]`: Reset kotak ROI manual dan mistar 3D.
     - `[G]`: Ganti algoritma `StereoSGBM` / `StereoBM` dan lihat perubahan **FPS**.
     - `[S]` / `[C]`: Simpan *screenshot* ke `results/1_stereo_measurement_demo.png`.
     - Klik kiri 2 titik bebas pada panel kiri untuk memakai **Mistar Ukur 3D** manual, dan `[Q]` untuk keluar.

5. **Langkah 2 & 3 (Single Kamera Mandiri): `2_single_camera_measure.py`**
   ```bash
   python 2_single_camera_measure.py --mode live --ref-width-cm 18.0 --ref-person-height-cm 170.0
   ```
   - Mengukur jarak dan ukuran menggunakan kamera kiri tersimpan (`data/camera_order.json`, atau `--source` manual) dengan metode *Triangle Similarity*. Sama-sama merekam background otomatis 5 detik di awal dan memakai warna `[K]` tersimpan.
   - **Kontrol `2_single_camera_measure.py`**: `[B]` rekam ulang background, `[K]` simpan warna objek, `[X]` hapus warna objek, `[O]`/`[M]`/`[R]` ROI manual cadangan, `[+]`/`[-]` ubah asumsi `W_ref`, `[S]`/`[C]` simpan *screenshot*, `[Q]` keluar.

6. **Langkah 3: Demo Perbandingan Stereo vs Single Kamera (`3_compare_stereo_vs_single.py`)**
   ```bash
   python 3_compare_stereo_vs_single.py --mode live --ref-width-cm 15.0 --gt-dist-cm 120.0 --gt-height-cm 28.0
   ```
   - Panel kanan (*Single Kamera*) memproyeksikan kotak deteksi yang sama dari panel *Stereo* menggunakan homografi agar yang dibandingkan murni metode pengukurannya, sementara detektor monokular tetap dijalankan untuk pengukuran FPS yang adil.
   - **Kontrol `3_compare_stereo_vs_single.py`**:
     - `[B]`: Rekam ulang background untuk kedua panel.
     - `[K]` / `[X]`: Klik objek di panel stereo untuk menyimpan warna HSV (diterapkan ke kedua panel) / hapus warna tersimpan.
     - `[O]` / `[M]` / `[R]`: Pilih/reset ROI manual cadangan (kotak manual dari panel stereo otomatis diproyeksikan ke panel single kamera).
     - `[C]`: Mulai atau hentikan perekaman metrik analisis bersih (`REC(...)`), lalu tekan `[Q]` untuk menulis `results/comparison_metrics.csv` dan `results/3_comparison_chart.png`.
     - `[S]`: Simpan *screenshot* ke `results/3_stereo_vs_single_frame.png`.
