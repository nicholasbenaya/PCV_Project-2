# Praktikum Pengolahan Citra dan Visi Komputer (PCV) - Project 2: Stereo Vision vs Single Camera Measurement

Implementasi sistem pengukuran jarak kedalaman ($Z$), dimensi fisik objek (tinggi, panjang/lebar, rentang ketebalan), serta jarak ruang 3D antara objek dan individu (mahasiswa) pada video menggunakan **Stereo Vision** dan **Single Camera**. Seluruh pemrosesan dibangun murni menggunakan **OpenCV (`cv2`) dan NumPy** tanpa model *deep learning* atau detektor terlatih (*No YOLO, No MediaPipe, No Haar Cascade XML*).

## Cakupan Spesifikasi Tugas

1. **0. Kalibrasi Stereo Kamera (Papan Catur)**: Ekstraksi sudut dalam sub-piksel (`findChessboardCorners` + `cornerSubPix`), kalibrasi intrinsik masing-masing lensa, kalibrasi ekstrinsik pasangan kamera (`stereoCalibrate`), serta rektifikasi epipolar (`stereoRectify`) hingga baris piksel kamera kiri dan kanan sejajar horizontal.
2. **1. Menghitung Jarak, Tinggi, Panjang/Lebar Objek dengan Individu (Mahasiswa) dalam Video**: Segmentasi simultan siluet mahasiswa (fusi *background subtraction* BGR+Lab dan deteksi rona kulit YCrCb) serta objek (segmentasi HSV, kontur geometri, atau pelacak aliran optik Lucas-Kanade), dilanjutkan triangulasi koordinat 3D $(X, Y, Z)$ dalam satuan sentimeter (`cm`).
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
│   ├── detector.py                       # Detektor klasik PCV (Mahasiswa + Objek: BGR/Lab diff, YCrCb, HSV, LK ROI)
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
Kalibrasi pada 18 pasang pose papan catur 3D ($9 \times 6$ sudut dalam, ukuran kotak $2.5\text{ cm}$) menghasilkan *RMS stereo reprojection error* sebesar `0.249 px` dan memulihkan panjang *baseline* `11.99 cm` (nilai asli `12.00 cm`).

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

### Opsi B: Demo Menggunakan 2 Kamera Fisik (2 Webcam USB / Laptop + DroidCam HP)

1. **Persiapan Dudukan Stereo & Papan Catur**
   - Cetak file `assets/chessboard_9x6.png` di kertas A4 dan tempel pada kardus/papan rata yang kaku. Ukur panjang sisi 1 kotak hitam menggunakan penggaris dalam satuan `cm` (misalnya `2.4 cm`).
   - Pasang 2 webcam sejajar menghadap arah yang sama dengan jarak antar lensa sekitar `8 cm` hingga `15 cm`. Rekatkan pada papan/meja dengan selotip agar posisi kedua kamera tidak bergeser lagi setelah dikalibrasi.

2. **Langkah 0: Jalankan Kalibrasi Stereo Papan Catur**
   ```bash
   python 0_stereo_calibration.py --mode live --left 0 --right 1 --cols 9 --rows 6 --square-cm 2.4
   ```
   - Arahkan papan catur agar seluruh sudut terdeteksi di kedua kamera secara bersamaan (indikator berubah hijau `CHESSBOARD LOCKED`).
   - Tekan `[SPASI]` (atau `[A]` untuk *auto-capture* tiap 2 detik) sambil memvariasikan jarak dan kemiringan papan hingga terkumpul 15 sampai 20 pasang foto.
   - Tekan `[C]` untuk menghitung matriks kalibrasi dan menyimpan `data/stereo_params.npz`. Jendela garis epipolar hijau akan muncul untuk membuktikan kedua kamera sudah sejajar lurus. Tekan `[Q]` untuk menutup.

3. **Langkah 1 & 2: Demo Pengukuran Objek + Mahasiswa + FPS**
   - Untuk *live* langsung dari 2 kamera:
     ```bash
     python 1_stereo_measure.py --mode live --left 0 --right 1
     ```
   - Atau jika ingin merekam video demo terlebih dahulu sebagai cadangan aman:
     ```bash
     python tools/record_stereo_video.py --left 0 --right 1 --out-dir data/recorded
     python 1_stereo_measure.py --mode video --left data/recorded/video_left.mp4 --right data/recorded/video_right.mp4 --bg-left data/recorded/bg_left.png
     ```
   - **Tombol Interaktif Saat Demo Berlangsung**:
     - Tekan `[B]` sekali saat latar kosong sebelum mahasiswa masuk ke dalam kamera agar segmentasi siluet bersih.
     - Masuk ke dalam frame sambil memegang atau berdiri di samping objek (kotak, buku, botol).
     - Tekan `[K]` lalu klik kiri pada objek di layar untuk mengunci warna HSV objek apa pun di ruangan kelas.
     - Bila objek tidak berwarna mencolok, tekan `[O]` untuk memilih kotak ROI objek dan `[M]` untuk memilih kotak ROI mahasiswa (dilacak otomatis dengan *Lucas-Kanade Optical Flow*).
     - Klik kiri 2 titik sembarang pada layar kiri untuk menggunakan **Mistar Ukur 3D** manual.
     - Tekan `[G]` untuk mengganti algoritma `StereoSGBM` dan `StereoBM` sambil mengamati perubahan nilai **FPS** di pojok kiri atas.

4. **Langkah 3: Demo Perbandingan dengan Single Kamera**
   - Jalankan layar komparasi berdampingan beserta pengukuran meteran asli (misalnya jarak objek diukur meteran `120 cm` dan tinggi asli objek `28 cm`, sedangkan asumsi lebar objek di *single camera* diset `15 cm`):
     ```bash
     python 3_compare_stereo_vs_single.py --mode live --left 0 --right 1 --ref-width-cm 15.0 --gt-dist-cm 120.0 --gt-height-cm 28.0
     ```
   - Tunjukkan kepada dosen/asisten dua fenomena utama:
     1. **FPS Single Kamera lebih tinggi** dibandingkan Stereo Kamera karena hanya memproses satu *stream* citra tanpa pencocokan disparitas.
     2. Putar objek menyamping (*yaw*) atau ganti dengan objek lain tanpa mengubah `--ref-width-cm`: hasil ukur jarak dan tinggi pada **Single Kamera langsung meleset jauh**, sedangkan **Stereo Kamera tetap akurat** mendekati ukuran meteran asli.
