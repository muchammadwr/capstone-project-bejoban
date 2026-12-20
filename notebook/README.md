# Dokumentasi Model Forecast Penjualan & Stok Ban — LightGBM Pooled

**Proyek:** Capstone — Sistem Prediksi Stok Toko Ban (Bejoban)
**Model:** LightGBM Global/Pooled (3 model quantile: P10, P50, P90)
**Kesesuaian:** `KONTRAK-API-AI.md` v1 — `POST /v1/prediksi`, `GET /v1/model`
**Versi model:** `lgbm-pooled-2026-12-15`

---

## 1. Ringkasan Eksekutif

Model ini memprediksi **jumlah ban terjual per minggu** (`terjual`) untuk setiap kombinasi
`produk_kode` × `cabang_kode`, lalu hasilnya dipakai untuk menghasilkan **rekomendasi
restock** (kapan dan berapa banyak harus pesan ulang). Satu model LightGBM dilatih di atas
**seluruh 666 kombinasi produk×cabang sekaligus** (pooled/global), bukan satu model per SKU.

| Metrik | Nilai |
|---|---|
| WAPE model (LightGBM P50) | **46,4%** |
| WAPE baseline (Moving Average 4 minggu) | 49,9% |
| Perbaikan terhadap baseline | **3,5 poin persen** |
| MAPE model | 55,1% |
| Cakupan interval 80% pada data uji | 87,4% (target ideal ±80%) |
| Horizon forecast | 12 minggu |
| Jumlah kombinasi produk×cabang | 666 |
| Total baris riwayat (data latih) | 34.632 baris (52 minggu × 666 kombinasi) |

> ⚠️ **Catatan metodologi yang berlaku untuk seluruh dokumen ini:** dataset yang dipakai
> adalah **data simulasi** — tanggal mingguannya disebar secara artifisial dari satu rekap
> bulanan, bukan histori transaksi asli. Seluruh angka akurasi di dokumen ini **mendemonstrasikan
> cara kerja pipeline model**, bukan klaim akurasi pada data penjualan sungguhan. Begitu data
> transaksi mingguan asli (BTU & KRG) tersedia, model perlu dilatih ulang dengan data tersebut.

---

## 2. Konteks & Tujuan

Sesuai `KONTRAK-API-AI.md`, layanan AI menerima riwayat penjualan + posisi stok dari backend,
lalu mengembalikan dua hal:

1. **`prediksi[]`** — prediksi jumlah terjual per minggu, 12 minggu ke depan, lengkap dengan
   rentang kepercayaan 80% (`batas_bawah`, `batas_atas`)
2. **`rekomendasi[]`** — saran restock (`saran_jumlah`, `saran_tanggal`) beserta `penjelasan`
   dalam Bahasa Indonesia

Model **tidak membuka database**; data masuk dan keluar murni lewat format JSON yang
dipetakan langsung dari/ke skema kontrak.

---

## 3. Dataset

### 3.1 Sumber & Karakteristik

| Properti | Nilai |
|---|---|
| Rentang waktu | 52 minggu historis + 12 minggu forecast |
| Granularitas | Mingguan, per `produk_kode` × `cabang_kode` |
| Jumlah SKU (produk Ban) | 333 |
| Cabang | BTU (Toko Utama), KRG (Karanglo) |
| Total baris riwayat | 34.632 (333 SKU × 2 cabang × 52 minggu) |
| **Persentase minggu dengan `terjual = 0`** | **47,6%** |

Persentase minggu kosong yang tinggi ini penting — artinya demand bersifat **intermittent**
(jarang tapi tidak hilang sepenuhnya), bukan deret yang kontinu. Ini jadi pertimbangan utama
dalam memilih algoritma (lihat Bagian 7).

### 3.2 Keterbatasan Data yang Diketahui

- Tanggal mingguan di dataset **disebar artifisial** dari satu rekap bulanan agregat — bukan
  tanggal transaksi asli. Pola musiman/tren yang "ditemukan" model bisa jadi adalah artefak
  dari cara data dibangkitkan, bukan pola bisnis asli.
- `cabang_kode` (BTU/KRG) dialokasikan dengan proporsi acak per SKU (55–85% ke BTU), bukan
  dari histori transaksi cabang yang sesungguhnya.
- `lead_time_hari` sebagian besar nilai default kontrak (5 hari), sebagian kecil disimulasikan
  acak (7–15 hari) untuk menguji jalur *override*, dan sebagian sengaja `null` untuk menguji
  *fallback* ke default.

### 3.3 Feature Engineering

| Fitur | Jenis | Cara didapat |
|---|---|---|
| `lag_1`, `lag_2` | Numerik | `terjual` 1 dan 2 minggu lalu, per kombinasi (pakai `.shift()`, bukan data masa depan) |
| `roll_mean_4`, `roll_mean_8` | Numerik | Rata-rata bergerak 4 & 8 minggu terakhir (di-*shift* 1 minggu agar tidak bocor) |
| `bulan`, `minggu_ke` | Numerik | Diturunkan dari tanggal `minggu` |
| `is_musim_hujan` | Biner | Bulan November–Maret (asumsi pola umum, bukan data cuaca riil) |
| `cabang_kode`, `merek_grup`, `kategori` | Kategorikal (native LightGBM) | — |
| `lebar`, `profil`, `ring` | Numerik | Diparsing dari teks `ukuran` via regex (lihat 3.4) |

`produk_kode` **sengaja tidak dipakai sebagai fitur** — supaya model belajar dari pola
(lag + atribut), bukan menghafal kode per SKU. Ini yang membuat model tetap bisa memberi
estimasi masuk akal untuk produk yang belum pernah dilihat (lihat Bagian 6).

### 3.4 Normalisasi Teks & Parsing Ukuran

- **Merek**: dinormalisasi (`lowercase` + `trim`), lalu dikelompokkan jadi **top-8 merek**
  (Hankook, Bridgestone, Dunlop, Sailun, Maxxis, Michelin, GT Radial, Laufenn) + `"lainnya"`
  (67 SKU merek ekor-panjang). Ini memastikan merek baru dari input user otomatis masuk
  `"lainnya"`, bukan bikin model gagal.
- **Ukuran** → `lebar`/`profil`/`ring` lewat regex, menangani pola `185/65 R15`,
  `31X10.5 R15`, dan `750 R16` (ban niaga tanpa profil). Baris yang gagal diparsing
  (sangat sedikit, format tidak baku) dibiarkan `NaN` — LightGBM menangani nilai hilang
  secara native tanpa perlu imputasi manual.

---

## 4. Metodologi — Split, Baseline, dan Pelatihan

### 4.1 Split Time-Based

Split dilakukan **berbasis waktu**, bukan acak — 12 minggu terakhir (selaras `horizon_minggu`
kontrak) disisihkan sebagai data uji:

| | Jumlah baris | Periode |
|---|---|---|
| Train | 25.974 | sampai 2026-09-14 |
| Test | 7.992 | 12 minggu setelahnya |

Split acak akan membuat model "mencontek" minggu depan saat berlatih (data leakage) — tidak
representatif untuk skenario forecasting sungguhan.

### 4.2 Baseline — Moving Average 4 Minggu

Sesuai kontrak (`wape_baseline`), baseline wajib adalah rata-rata bergerak 4 minggu
(`roll_mean_4` yang sama dipakai sebagai fitur). WAPE baseline: **49,9%**.

### 4.3 Model — 3× LightGBM Quantile Regression

Tiga model dilatih dengan **fitur dan data yang identik**, bedanya hanya `alpha` di
`objective='quantile'`:

| Model | `alpha` | Fungsi |
|---|---|---|
| P10 | 0,1 | `batas_bawah` |
| P50 | 0,5 | `prediksi` (titik tengah) |
| P90 | 0,9 | `batas_atas` |

Parameter: `n_estimators=300`, `max_depth=5`, `learning_rate=0,05`, `num_leaves=31`,
`min_child_samples=20`.

---

## 5. Hasil Evaluasi & Akurasi

### 5.1 Tabel Metrik Lengkap

| Model | WAPE (%) | MAPE (%) | MAE | RMSE | Cakupan 80% (%) |
|---|---|---|---|---|---|
| Baseline (MA-4) | 49,87 | 55,44 | 0,951 | — | — |
| **LightGBM (P50)** | **46,38** | 55,05 | 0,884 | 1,694 | 87,4 |
| Perbaikan vs baseline | **+3,49 poin** | +0,38 poin | +0,067 | — | — |

**Kenapa WAPE dipakai sebagai metrik utama, bukan MAPE:** dengan 47,6% minggu bernilai
`terjual = 0`, MAPE secara matematis tidak terdefinisi (pembagian dengan nol) untuk hampir
setengah data, sehingga nilainya harus dihitung hanya dari minggu `aktual > 0` — membuatnya
kurang representatif dan bisa menyesatkan. WAPE (total selisih absolut dibagi total aktual)
tidak punya masalah ini dan tetap valid dihitung di seluruh data, termasuk minggu bernilai 0.
MAPE tetap dilaporkan karena memang diwajibkan field-nya di kontrak (`GET /v1/model`), bukan
karena dianggap metrik yang lebih baik di kasus ini.

### 5.2 Kurva Loss Training

| Iterasi | MAE Train | MAE Test |
|---|---|---|
| Akhir (iterasi ke-300) | 0,8467 | 0,8861 |

Selisih MAE train vs test relatif kecil (0,04) — tidak ada indikasi *overfitting* parah.
Model generalisasi cukup baik dari data latih ke data uji.

### 5.3 Feature Importance

| Peringkat | Fitur | Importance (jumlah split) |
|---|---|---|
| 1 | `roll_mean_8` | 2.647 |
| 2 | `roll_mean_4` | 1.501 |
| 3 | `lebar` | 1.230 |
| 4 | `minggu_ke` | 707 |
| 5 | `merek_grup` | 589 |
| 6 | `cabang_kode` | 575 |
| 7 | `profil` | 515 |
| 8 | `ring` | 422 |
| 9 | `bulan` | 300 |
| 10 | `lag_2` | 236 |
| 11 | `lag_1` | 227 |
| 12 | `is_musim_hujan` | 25 |
| 13 | `kategori` | 0 |

**Catatan penting:**
- **Rata-rata bergerak (`roll_mean_8`, `roll_mean_4`) jauh lebih dominan** dibanding `lag_1`/`lag_2`
  mentah — masuk akal untuk data intermittent: nilai 1 minggu tunggal terlalu bising (sering 0
  lalu tiba-tiba laku beberapa unit), sedangkan rata-rata jangka lebih panjang menangkap
  "tingkat demand dasar" dengan lebih stabil.
- **`is_musim_hujan` nyaris tidak dipakai model (importance 25)** — mengindikasikan sinyal
  musiman yang diasumsikan secara domain (ban laku lebih banyak musim hujan) **tidak benar-benar
  tertangkap di data simulasi ini**, kemungkinan karena tanggalnya artifisial sehingga pola
  musiman asli (jika ada) tidak ikut tersimulasikan.
- **`kategori` importance = 0** — wajar, karena di dataset ini semua baris memang berkategori
  "Ban" (konstan), jadi tidak ada informasi yang bisa dipelajari dari fitur ini. Fitur ini baru
  akan berguna kalau model nanti diperluas ke kategori lain (Velg, Oli, dll.).
- **`lebar` (dimensi ban) ternyata sangat penting** (peringkat ke-3) — mengonfirmasi keputusan
  memecah `ukuran` jadi `lebar`/`profil`/`ring` numerik adalah tepat, bukan cuma formalitas.

---

## 6. Penanganan Kasus Khusus (Fallback)

### 6.1 Produk dengan Riwayat Tercatat Tapi Tidak Pernah Laku

Ditemukan **3 dari 666 kombinasi** (0,45%) yang tercatat 52 minggu penuh tapi `terjual`-nya
selalu 0. Untuk kasus ini, prediksi model di-*override* dengan rata-rata produk lain yang
**sekategori dan seukuran ring sama**:

| Kombinasi | Hasil |
|---|---|
| BAN-008 / KRG | Dapat fallback dari 9 produk sejenis |
| BAN-049 / KRG | Tidak ditemukan produk sejenis → prediksi default 0, dilaporkan di `peringatan` |
| BAN-236 / KRG | Tidak ditemukan produk sejenis → prediksi default 0, dilaporkan di `peringatan` |

### 6.2 Produk Benar-Benar Baru (0 Baris Riwayat)

Skenario ini **diuji secara eksplisit** dengan menyisipkan 1 produk fiktif (`BAN-BARU-TEST`)
yang ada di tabel `produk`/`stok` tapi sengaja **tidak ada satu baris pun** di `riwayat` —
mensimulasikan produk yang baru ditambahkan owner ke aplikasi. Hasilnya: model berhasil
memberi estimasi dari rata-rata 78 produk sekategori+ring yang sama, lalu kasus uji ini
dibuang dari output final (tidak ikut dilaporkan sebagai produk sungguhan).

### 6.3 Validasi Kode Tidak Dikenal

Diuji dengan menyisipkan 2 baris `stok` palsu: satu dengan `produk_kode` yang tidak terdaftar
(`BAN-TIDAK-ADA`), satu dengan `cabang_kode` di luar `{BTU, KRG}` (`SBY`). Keduanya berhasil
terdeteksi dan tidak ikut diproses — sesuai aturan kontrak bahwa kode tak dikenal "dilewati
dan disebut di `peringatan`".

---

## 7. Penilaian Pemilihan Algoritma

### 7.1 Kenapa LightGBM (Pooled/Global)?

| Pertimbangan | Alasan |
|---|---|
| **Skalabilitas** | Satu model menangani 666 kombinasi sekaligus — tidak perlu melatih/menyimpan ratusan model terpisah. Penting karena server produksi hanya punya 1 vCPU. |
| **Cold-start** | Karena `produk_kode` tidak dipakai sebagai fitur, model bisa memberi estimasi untuk produk yang belum pernah dilihat (lewat atribut kategori/merek/ring yang mirip) — terbukti di Bagian 6.2. |
| **Fitur heterogen** | LightGBM native mendukung kombinasi fitur numerik + kategorikal + nilai hilang (`NaN`) tanpa pra-pemrosesan rumit — cocok untuk data atribut produk yang tidak selalu lengkap. |
| **Interval prediksi** | Quantile regression (P10/P50/P90) memberi `batas_bawah`/`batas_atas` secara langsung, sesuai kebutuhan `interval: 0.8` di kontrak, tanpa asumsi distribusi normal. |

### 7.2 Keterbatasan & Risiko yang Perlu Disadari

1. **Perbaikan atas baseline masih tipis (3,5 poin WAPE).** Model mengungguli baseline, tapi
   tidak dramatis — WAPE 46% masih tergolong tinggi untuk konteks bisnis (rata-rata prediksi
   meleset hampir separuh dari nilai aktual). Ini **wajar diharapkan** mengingat sifat data
   yang sangat intermittent, bukan tanda model "jelek", tapi jangan disajikan sebagai hasil
   yang sudah optimal.
2. **Sinyal musiman tidak tertangkap** (`is_musim_hujan` importance sangat rendah) — kemungkinan
   besar karena keterbatasan data simulasi, tapi perlu divalidasi ulang dengan data asli:
   apakah memang tidak ada pola musiman, atau modelnya belum cukup kuat menangkapnya.
3. **Pooled model tidak optimal untuk semua segmen.** Berdasarkan analisis segmentasi
   sebelumnya (klasifikasi Syntetos-Boylan), 68% kombinasi produk×cabang bersifat
   *intermittent* (ADI≥1,32, CV²<0,49). Algoritma khusus seperti **Croston's Method / SBA**
   secara teori lebih cocok untuk sebagian besar segmen ini — LightGBM pooled dipilih di
   sini karena pertimbangan skalabilitas & cold-start, **bukan karena terbukti lebih akurat
   di segmen intermittent**. Perbandingan head-to-head WAPE per segmen (intermittent vs
   smooth) belum dilakukan dan disarankan sebagai langkah validasi lanjutan.
4. **Cakupan interval 87,4% (vs target 80%)** menunjukkan interval P10–P90 sedikit terlalu
   lebar (konservatif) — bisa jadi membuat `batas_bawah`/`batas_atas` di aplikasi terlihat
   kurang presisi bagi pengguna. Bisa di-*tuning* lebih lanjut di iterasi berikutnya.
5. **Data pelatihan sangat terbatas (52 minggu)** — idealnya 2–3× lebih panjang untuk
   menangkap pola musiman tahunan dengan andal. Hasil saat ini representatif untuk
   menunjukkan pipeline bekerja, bukan model matang siap produksi penuh.

### 7.3 Rekomendasi Lanjutan

- Latih **Croston/SBA** sebagai pembanding khusus untuk 455 kombinasi *intermittent*, lalu
  bandingkan WAPE-nya head-to-head dengan LightGBM pada segmen yang sama.
- Setelah data transaksi mingguan **asli** (BTU & KRG) tersedia, ulangi seluruh pipeline ini
  tanpa mengubah strukturnya — cukup ganti sumber data di awal notebook.
- Pertimbangkan menambah fitur eksternal nyata (bukan asumsi) seperti data cuaca aktual atau
  kalender promosi, menggantikan `is_musim_hujan` yang saat ini berbasis asumsi bulan saja.

---

## 8. Kesesuaian dengan Kontrak API

| Item kontrak | Status |
|---|---|
| `prediksi[]` — tepat `horizon_minggu` baris per pasangan di `stok` | ✅ |
| `rekomendasi[]` — 1 baris per pasangan, termasuk `penjelasan` (templat, ≤300 karakter) | ✅ |
| `GET /v1/model` — `wape`, `mape`, `wape_baseline`, `dilatih_pada` | ✅ |
| Produk riwayat <8 minggu tetap diprediksi | ✅ (tertangkap otomatis via fitur lag/rolling yang tersedia) |
| Produk 0 baris riwayat sama sekali | ✅ (diuji eksplisit) |
| Kode produk/cabang tidak dikenal → `peringatan` | ✅ (diuji eksplisit) |
| `minggu_mulai` sebagai parameter dari request | ⚠️ Di notebook ini masih diturunkan dari data — **wajib diparameterisasi** saat dibungkus jadi endpoint API sungguhan |
| Isi `penjelasan`: templat vs generatif | ⏳ Memakai templat sementara — menunggu keputusan resmi tim (poin 3 "Masih perlu disepakati") |

---

## 9. Artefak yang Dihasilkan

| File | Isi |
|---|---|
| `lgbm_pooled_p10.pkl`, `_p50.pkl`, `_p90.pkl` | Model terlatih (quantile 0,1 / 0,5 / 0,9) |
| `prediksi_mingguan_ban.csv` | 7.992 baris prediksi 12 minggu, seluruh kombinasi produk×cabang |
| `rekomendasi_restock_ban.csv` | 666 baris rekomendasi restock + `penjelasan` |
| `contoh_respons_prediksi.json` | Payload lengkap persis skema `POST /v1/prediksi` |
| `info_model.json` | Payload persis skema `GET /v1/model` |

---

*Dokumen ini dibuat sebagai bagian dari proyek capstone. Seluruh angka akurasi bersumber dari
eksekusi aktual notebook `Model_LightGBM_Pooled_Ban.ipynb` pada data simulasi — lihat catatan
metodologi di Bagian 1 sebelum mengutip angka-angka ini di luar konteks validasi pipeline.*
