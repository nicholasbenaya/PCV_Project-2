# Laporan Project 2 PCV: Pengukuran 3D Berbasis Stereo Vision vs Single Camera

Laporan ini mendokumentasikan implementasi dan pengujian sistem pengukuran jarak, dimensi fisik, serta jarak ruang 3D antara objek dan mahasiswa pada video menggunakan pasangan kamera stereo dan kamera tunggal. Seluruh alur pemrosesan dibangun memakai OpenCV dan NumPy klasik tanpa model deep learning maupun detektor terlatih.

## 1. Deskripsi Sistem dan Perangkat Uji

Pengujian lapangan dilakukan menggunakan dua webcam USB beresolusi 640 x 480 piksel (format MJPG) yang dipasang sejajar horizontal dengan urutan kamera tersimpan kiri = 2 dan kanan = 1. Kalibrasi stereo memakai papan catur berukuran 10 x 7 kotak (9 x 6 sudut dalam) dengan sisi masing-masing kotak 2,5 cm. Subjek mahasiswa pada pengujian memiliki tinggi badan asli sekitar 168-169 cm, dan objek uji berupa botol tumbler yang dipegang di depan atau di samping badan.

Keseluruhan proyek terdiri atas empat program berurutan:

| Tahap | Skrip | Fungsi Utama |
| :--- | :--- | :--- |
| Tahap 0 | `0_stereo_calibration.py` | Deteksi sudut papan catur sub-piksel, kalibrasi gabungan intrinsik dan ekstrinsik stereo, serta rektifikasi epipolar. |
| Tahap 1 & 2 | `1_stereo_measure.py` | Pelacakan mahasiswa dan objek (ROI manual Optical Flow `[M]` / `[O]` serta deteksi latar berbasis kedalaman), peta disparitas SGBM/BM, pengukuran 3D, dan penghitung FPS. |
| Tahap 2 & 3 | `2_single_camera_measure.py` | Pengukuran jarak dan dimensi pada kamera kiri tunggal berbasis *Triangle Similarity* beserta FPS. |
| Tahap 3 | `3_compare_stereo_vs_single.py` | Komparasi langsung pada frame dan kotak ROI yang sama antara Stereo Kamera vs Single Kamera, disertai ekspor CSV dan grafik. |

## 2. Video Input dan Citra Latar Belakang

Data uji direkam secara sinkron menggunakan `tools/record_stereo_video.py` dalam kondisi pencahayaan dalam ruangan pada jarak sekitar 2,4-2,7 m agar seluruh tubuh dan objek masuk utuh ke frame kamera. Rekaman berdurasi 34,24 detik pada 25,0 FPS (total 856 frame beresolusi 640 x 480 piksel per kamera).

<video controls width="100%" src="results/input_stereo_side_by_side.mp4"></video>

![Cuplikan Video Input Stereo Kiri dan Kanan](results/input_stereo_preview.gif)

Video sumber asli dan versi penggabungan side-by-side dapat diakses melalui berkas berikut:
- Video gabungan side-by-side (MP4 H.264, 0,36 MB): [results/input_stereo_side_by_side.mp4](results/input_stereo_side_by_side.mp4)
- Video rekaman kamera kiri lokal (640 x 480, 25 FPS, 856 frame): [data/recorded/video_left.mp4](data/recorded/video_left.mp4)
- Video rekaman kamera kanan lokal (640 x 480, 25 FPS, 856 frame): [data/recorded/video_right.mp4](data/recorded/video_right.mp4)

Sebelum mahasiswa memasuki frame, sepasang citra latar belakang kosong direkam terlebih dahulu sebagai acuan *background subtraction* dan peta disparitas latar pada detektor.

![Citra Background Kosong Kiri dan Kanan](results/input_background_pair.jpg)

## 3. Formulasi Matematis

### 3.1 Triangulasi Kedalaman dan Dimensi Stereo Kamera

Setelah pasangan citra kiri dan kanan direktifikasi dengan `initUndistortRectifyMap`, koordinat vertikal titik yang bersesuaian menjadi sejajar ($v_L = v_R$) dan perbedaan posisi horizontal membentuk disparitas $d = u_L - u_R$ dalam piksel. Dari panjang fokus ter-rektifikasi $f = P_1(0,0)$ dan jarak antar pusat optik kamera (*baseline*) $B = \|T\|$ dalam cm, jarak kedalaman $Z$ dihitung tanpa asumsi ukuran objek:

$$Z = \frac{f \cdot B}{d}$$

Ukuran tampak fisik (lebar $W$, tinggi $H$) serta koordinat 3D pusat massa relatif terhadap kamera diperoleh dari proyeksi perspektif:

$$W = \frac{w_{\text{px}} \cdot Z}{f}, \qquad H = \frac{h_{\text{px}} \cdot Z}{f}, \qquad X = \frac{(u_c - c_x) \cdot Z}{f}, \qquad Y = \frac{(v_c - c_y) \cdot Z}{f}$$

Jarak ruang 3D antara pusat massa objek dan mahasiswa dihitung melalui jarak Euclidean 3D:

$$D_{\text{3D}} = \sqrt{(X_{\text{obj}} - X_{\text{mhs}})^2 + (Y_{\text{obj}} - Y_{\text{mhs}})^2 + (Z_{\text{obj}} - Z_{\text{mhs}})^2}$$

### 3.2 Estimasi Jarak pada Single Kamera (Triangle Similarity)

Kamera tunggal hanya melihat proyeksi 2D tanpa informasi paralaks binokular, sehingga kedalaman $Z_{\text{mono}}$ harus diestimasi menggunakan lebar referensi objek $W_{\text{ref}}$ atau tinggi referensi subjek yang diketahui sebelumnya:

$$Z_{\text{mono}} = \frac{f_x \cdot W_{\text{ref}}}{w_{\text{px}}}, \qquad H_{\text{mono}} = \frac{h_{\text{px}} \cdot Z_{\text{mono}}}{f_y}$$

Apabila lebar kotak pada gambar tidak persis sama dengan nilai asumsi $W_{\text{ref}}$, atau apabila objek sedikit berputar dan mengubah proyeksi $w_{\text{px}}$, seluruh skala kedalaman dan tinggi ikut bergeser secara proporsional.

## 4. Tahap 0: Kalibrasi Stereo Kamera (`0_stereo_calibration.py`)

Kalibrasi stereo dijalankan memakai optimasi gabungan `cv2.stereoCalibrateExtended` dengan constraint `CALIB_SAME_FOCAL_LENGTH` serta penolakan pasangan outlier otomatis terhadap error proyeksi ulang. Dari total 27 pasang foto papan catur yang diambil dalam mode live (dengan gerbang ketenangan 5 frame diam), sebanyak 2 pasang dengan error tinggi (`pair_11.png` dan `pair_26.png`) dibuang otomatis sehingga tersisa 25 pasang valid.

Parameter aktif yang tersimpan di [data/stereo_params_summary.json](data/stereo_params_summary.json) memberikan kualitas kalibrasi bagus di seluruh indikator:

| Parameter Kalibrasi | Nilai Terukur | Keterangan |
| :--- | :--- | :--- |
| Resolusi citra | 640 x 480 px | Ukuran frame per kamera |
| Pasangan foto dipakai | 25 pasang | `pair_11.png` dan `pair_26.png` ditolak |
| Panjang fokus rektifikasi ($f$) | 517,478 px | Dari matriks proyeksi $P_1(0,0)$ |
| Baseline stereo ($B$) | 11,2409 cm | Jarak antar kedua pusat optik kamera |
| Pusat utama rektifikasi ($c_x, c_y$) | (320,80 ; 239,48) px | Berada di tengah gambar (deviasi horizontal sangat kecil) |
| Vektor translasi ($T_x, T_y, T_z$) | [-11,2396 ; -0,0511 ; 0,1682] cm | Rasio pergeseran kedalaman $T_z$ hanya 1,5% dari baseline |
| RMS reprojection kiri / kanan | 0,2160 px / 0,2151 px | Error sub-piksel tiap kamera |
| RMS reprojection stereo | 0,2262 px | Di bawah ambang 0,60 px |

![Verifikasi Rektifikasi Epipolar](results/0_epipolar_rectification.png)

Garis epipolar hijau pada bagian bawah gambar verifikasi melewati sudut-sudut papan catur yang bersesuaian pada ketinggian vertikal $y$ yang sejajar antara citra kiri dan kanan setelah rektifikasi.

## 5. Tahap 1 & 2: Pengukuran 3D Stereo Kamera dan FPS (`1_stereo_measure.py`)

Pengukuran 3D pada `1_stereo_measure.py` dijalankan pada video rekaman menggunakan algoritma `StereoSGBM` dan pelacakan kotak ROI manual (`[M]` untuk mahasiswa dan `[O]` untuk objek tumbler) berbasis *Lucas-Kanade Optical Flow*. Untuk siluet badan (`MAHASISWA [MANUAL]`), nilai disparitas diambil khusus dari pita tengah torso (baris 15%-55% kotak) supaya piksel latar belakang di tepi kotak tidak menggeser estimasi jarak $Z$ menjadi terlalu jauh.

![Hasil Pengukuran Stereo Kamera](results/1_stereo_measurement_demo.png)

Cuplikan hasil pengukuran dari [results/1_stereo_measurement_demo.png](results/1_stereo_measurement_demo.png) memperlihatkan performa sebagai berikut:

| Besaran Terukur | Nilai pada Frame Uji | Keterangan |
| :--- | :--- | :--- |
| Kecepatan pemrosesan (FPS) | 12,4 FPS (81,0 ms/frame) | Dua stream + rektifikasi + `StereoSGBM` + triangulasi |
| Mahasiswa jarak $Z$ | 272,1 cm | Dihitung dari disparitas torso tanpa asumsi tinggi badan |
| Mahasiswa tinggi terukur | 171,4 cm | Selisih sekitar 2,4-3,4 cm (~1,5-2,0%) dari tinggi asli 168-169 cm |
| Objek (tumbler) jarak $Z$ | 241,2 cm | Disparitas median 24,1 px; rentang tebal 1,3 cm |
| Objek dimensi tampak ($W \times H$) | 11,7 cm x 27,5 cm | Ukuran kotak ROI objek tanpa input ukuran referensi |
| Jarak 3D Objek ke Mahasiswa | 55,5 cm ($dZ = 30,9\text{ cm}$) | Posisi botol berada sekitar 30,9 cm di depan badan mahasiswa |

Pengukuran tinggi mahasiswa (171,4 cm) berada dekat dengan tinggi asli subjek (168-169 cm). Selisih beberapa sentimeter disebabkan resolusi kuantisasi disparitas pada jarak ~2,7 m (~22 px untuk baseline 11,24 cm), di mana pergeseran 1 piksel berkorespondensi sekitar 4% jarak.

## 6. Tahap 2 & 3: Pengukuran Single Kamera Mandiri dan FPS (`2_single_camera_measure.py`)

Program kedua mengukur kedalaman dan dimensi hanya dari kamera kiri yang telah di-*undistort*, dengan melacak kotak ROI manual `[M]` dan `[O]` lalu mengaplikasikan persamaan *Triangle Similarity* menggunakan nilai asumsi bawaan program ($W_{\text{ref}} = 18,0\text{ cm}$ untuk objek dan tinggi acuan default $82,0\text{ cm}$ untuk subjek).

![Hasil Pengukuran Single Kamera](results/2_single_camera_demo.png)

Hasil pengukuran dari [results/2_single_camera_demo.png](results/2_single_camera_demo.png) terangkum pada tabel berikut:

| Besaran Terukur | Nilai pada Frame Uji | Keterangan |
| :--- | :--- | :--- |
| Kecepatan pemrosesan (FPS) | 17,8 FPS (56,8 ms/frame) | Tanpa komputasi disparitas stereo |
| Objek (tumbler) jarak $Z$ | 386,5 cm | Mengikuti asumsi $W_{\text{ref}} = 18,0\text{ cm}$ |
| Objek dimensi ($W \times H$) | 18,0 cm x 42,0 cm | Lebar dikunci ke $W_{\text{ref}}$; tinggi ikut terskala menjadi 42,0 cm |
| Mahasiswa jarak $Z$ & tinggi | $Z = 130,0\text{ cm}$, tinggi = 82,0 cm | Mengikuti asumsi bawaan tinggi acuan 82,0 cm |
| Jarak 3D Objek ke Mahasiswa | 273,2 cm ($dZ = 256,5\text{ cm}$) | Tampak objek berada 2,56 m di belakang badan akibat perbedaan skala referensi |

Hasil ini menunjukkan langsung ketergantungan mutlak kamera tunggal terhadap kebenaran ukuran referensi. Ketika `W_ref` disetel 18,0 cm padahal lebar tumbler lebih kecil dari itu, estimasi jarak melonjak dari ~241 cm menjadi 386,5 cm dan tinggi tumbler terbaca 42,0 cm. Hal yang sama terjadi pada jarak 3D antar objek-mahasiswa karena masing-masing memakai referensi terpisah yang tidak selalu sebanding dengan ukuran fisik sebenarnya.

## 7. Tahap 3: Komparasi Langsung Stereo Kamera vs Single Kamera (`3_compare_stereo_vs_single.py`)

Pada program ketiga, kotak ROI manual `[M]` dan `[O]` dipasang pada panel Stereo lalu diproyeksikan otomatis ke panel Single Kamera menggunakan transformasi homografi agar perbandingan berfokus murni pada metode estimasi kedalaman dan kecepatan komputasi. Perekaman metrik dijalankan selama 114 frame bersih setelah menekan tombol `[C]`, dengan parameter Single Kamera disetel ke `W_ref = 6,5 cm`.

![Tangkapan Layar Komparasi Stereo vs Single Kamera](results/3_stereo_vs_single_frame.png)

Pada tangkapan layar frame terakhir perekaman ([results/3_stereo_vs_single_frame.png](results/3_stereo_vs_single_frame.png), `REC(113)`):
- Panel Stereo berjalan pada 13,0 FPS (77,3 ms), mengukur Mahasiswa pada `Z = 273,7 cm` dengan `Tinggi = 172,4 cm`, Objek pada `Z = 241,0 cm` (`W = 11,2 cm`, `H = 23,8 cm`, disparitas 24,1 px, rentang tebal 2,5 cm), serta jarak 3D Objek ke Mahasiswa `60,5 cm` (`dZ = 32,7 cm`).
- Panel Single Kamera berjalan pada 32,6 FPS (30,9 ms) dengan `W_ref = 6,5 cm`, mengukur Mahasiswa pada `Z = 129,2 cm` (`Tinggi = 82,0 cm` sesuai default referensi monokular), Objek pada `Z = 134,0 cm` (`W = 6,5 cm`, `H = 13,5 cm`), dan jarak 3D Objek ke Mahasiswa `29,6 cm` (`dZ = 4,8 cm`).

### 7.1 Statistik Kuantitatif 114 Frame (`results/comparison_metrics.csv`)

Berikut statistik seluruh kolom terukur dari 114 frame yang tercatat pada [results/comparison_metrics.csv](results/comparison_metrics.csv):

| Metrik (114 Frame) | Stereo Kamera (Mean ± Std) | Stereo (Min - Max) | Single Kamera (Mean ± Std) | Single (Min - Max) |
| :--- | :--- | :--- | :--- | :--- |
| Jarak Objek $Z$ (cm) | 241,44 ± 0,53 | 240,63 - 242,87 | 133,99 ± 0,00 | 133,99 - 133,99 |
| Lebar Kotak Objek $W$ (cm) | 11,20 ± 0,02 | 11,16 - 11,26 | 6,50 ± 0,00 | 6,50 - 6,50 |
| Tinggi Objek $H$ (cm) | 23,80 ± 0,05 | 23,71 - 23,94 | 13,52 ± 0,00 | 13,52 - 13,52 |
| Jarak 3D Objek ke Mahasiswa (cm) | 60,80 ± 2,12 | 57,08 - 65,31 | 29,12 ± 0,40 | 28,34 - 29,60 |
| Kecepatan Pemrosesan (FPS) | 13,00 ± 0,25 | 11,98 - 13,48 | 32,50 ± 0,58 | 30,78 - 33,55 |

![Grafik Komparasi Jarak, Tinggi, dan FPS](results/3_comparison_chart.png)

### 7.2 Analisis Perbandingan Hasil

1. Ketahanan terhadap ketidakpastian ukuran dan batas kotak. Pada pengujian 114 frame, kotak ROI objek memiliki lebar piksel rata-rata yang bersesuaian dengan lebar fisik 11,20 cm (termasuk sedikit ruang pinggir dan jari yang memegang botol), sehingga ketika Single Kamera diberi asumsi lebar referensi botol `W_ref = 6,5 cm`, estimasi jarak dan tingginya turun menjadi 133,99 cm dan 13,52 cm (terskala sebesar $6{,}5 / 11{,}20 \approx 0{,}58\times$). Di sisi lain, Stereo Kamera tetap menghasilkan jarak 241,44 ± 0,53 cm dan tinggi tumbler 23,80 ± 0,05 cm karena nilai $Z$ diambil dari disparitas permukaan botol, bukan dari perbandingan lebar kotak terhadap asumsi referensi.
2. Konsistensi posisi relatif 3D antara dua objek. Karena kamera tunggal mengandalkan skala terpisah untuk objek ($W_{\text{ref}} = 6{,}5\text{ cm}$) dan mahasiswa (tinggi default `82,0 cm`), selisih kedalaman $dZ$ menyusut menjadi 4,8 cm dan jarak 3D menjadi 29,12 ± 0,40 cm. Pada Stereo Kamera, kedua entitas berbagi satu ruang metrik 3D dari kalibrasi yang sama, menghasilkan jarak 3D Objek ke Mahasiswa 60,80 ± 2,12 cm (`dZ = 32,7 cm` pada frame ke-113) yang konsisten dengan posisi tangan memegang botol di depan samping badan.
3. Kestabilan sinyal antar frame dan kecepatan FPS. Pada rekaman ketika pengguna berdiri cukup diam selama 114 frame, lebar piksel kotak bulat stabil sehingga kurva oranye Single Kamera tampak datar sempurna (`std = 0,00 cm`), sedangkan pengukuran Stereo berfluktuasi tipis di kisaran `std = 0,53 cm` untuk jarak $Z$ dan `std = 0,05 cm` untuk tinggi akibat resolusi sub-piksel pencocokan stereo. Dari sisi performa komputasi, Single Kamera unggul 2,5 kali lebih cepat (`32,50 FPS` dibanding `13,00 FPS` pada Stereo Kamera) karena hanya memproses satu aliran gambar tanpa pencocokan `StereoSGBM`.

| Aspek Pembanding | Stereo Kamera (2 Kamera) | Single Kamera (1 Kamera) |
| :--- | :--- | :--- |
| Prinsip pengukuran kedalaman | Triangulasi disparitas binokular $Z = (f \cdot B)/d$ | *Triangle Similarity* berbasis asumsi $W_{\text{ref}}$ |
| Ketergantungan terhadap asumsi ukuran | Tidak memerlukan ukuran referensi objek | Bergantung langsung pada kesesuaian $W_{\text{ref}}$ terhadap lebar kotak $w_{\text{px}}$ |
| Akurasi uji dimensi subjek & objek | Tinggi mhs 171,4-172,4 cm (asli 168-169 cm); objek 23,80 cm | Tinggi objek 13,52 cm (dengan $W_{\text{ref}} = 6{,}5\text{ cm}$) atau 42,0 cm (dengan $W_{\text{ref}} = 18{,}0\text{ cm}$) |
| Kestabilan jarak 3D antar entitas | Konsisten dalam satu sistem koordinat (60,80 cm; $dZ \approx 32{,}7\text{ cm}$) | Meleset saat asumsi ukuran dua entitas tidak proporsional |
| Kecepatan eksekusi rata-rata | 13,00 FPS (uji 114 frame); 12,4 FPS (Program 1) | 32,50 FPS (uji 114 frame); 17,8 FPS (Program 2 mandiri) |
| Persiapan perangkat keras | Membutuhkan kalibrasi stereo dan dudukan kamera sejajar | Cukup kalibrasi intrinsik satu kamera |

## 8. Kesimpulan

Implementasi Stereo Vision klasik berbasis OpenCV dan NumPy pada Project 2 berhasil merekonstruksi kedalaman, dimensi fisik, dan jarak ruang 3D antara objek dan mahasiswa pada video nyata tanpa model pembelajaran mendalam. Kalibrasi stereo gabungan mencapai galat reprojection stereo 0,2262 px dengan baseline 11,2409 cm (`tz_ratio = 1,5%`), yang menghasilkan pengukuran tinggi badan 171,4-172,4 cm terhadap tinggi asli 168-169 cm serta dimensi objek terukur 23,80 ± 0,05 cm pada jarak 241,44 ± 0,53 cm. Dibandingkan Single Kamera yang mencapai kecepatan lebih tinggi (32,50 FPS vs 13,00 FPS), metode Stereo jauh lebih andal dalam menjaga kebenaran skala jarak dan tinggi ketika kotak pelacakan maupun asumsi ukuran fisik objek tidak diketahui secara presisi.
