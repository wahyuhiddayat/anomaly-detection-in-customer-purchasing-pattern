# Anomaly Detection in Customer Purchasing Patterns

Proyek ini bertujuan untuk mengidentifikasi pola pembelian yang tidak lazim pada data transaksi toko online di Inggris. Pelanggan dikelompokkan menggunakan RFM dan K-Means, kemudian FP-Growth digunakan untuk menemukan produk yang sering dibeli bersama pada setiap segmen. Association rules yang dihasilkan dianalisis menggunakan Isolation Forest dan Local Outlier Factor (LOF) untuk mendeteksi pola yang menyimpang.

[![Denah toko dengan delapan pasangan produk anomali pada segmen Casual](dashboard/preview.webp)](https://wahyuhiddayat.github.io/anomaly-detection-in-customer-purchasing-pattern/dashboard/)

Hasil analisis dapat dibaca melalui [notebook](notebook/anomaly_detection.ipynb), [paper](paper/main.pdf), dan [slide presentasi](deck/anomaly_detection.pdf). Pasangan produk pada setiap segmen juga dapat dilihat melalui [denah toko interaktif](https://wahyuhiddayat.github.io/anomaly-detection-in-customer-purchasing-pattern/dashboard/).

## Hasil

Isolation Forest dan LOF sama-sama mendeteksi 47 dari 1.275 association rules (3,7%) sebagai anomali.

| Segmen | Pelanggan | Rules | Rules valid | Rules anomali |
|---|---:|---:|---:|---:|
| Casual Buyers | 2.929 | 177 | 100% | 10 |
| Inactive Customers | 1.062 | 138 | 95% | 8 |
| Frequent Mid-to-High Value | 306 | 136 | 96% | 10 |
| Loyal High-Value | 19 | 824 | 89% | 19 |
| VIP/Wholesale | 3 | - | - | - |

Rules dinyatakan valid apabila tetap memiliki lift minimal 1,2 pada pelanggan yang tidak digunakan dalam pembentukan rules. Association rules tidak dibentuk untuk segmen VIP karena hanya terdiri dari 3 pelanggan.

Temuan utama dari analisis ini adalah sebagai berikut:

- **Kontribusi belanja:** Segmen Frequent, Loyal, dan VIP mencakup sekitar 8% pelanggan, tetapi menyumbang 52% dari total belanja.
- **Perbedaan antarsegmen:** Sebanyak 29 dari 793 pasangan produk unik terdeteksi sebagai anomali. Dari jumlah tersebut, 21 pasangan menjadi anomali di satu segmen dan 8 pasangan di dua segmen.
- **Contoh anomali:** Pasangan bag dan lunch bag tergolong normal di segmen Inactive dengan support sebesar 5,6%, tetapi menjadi anomali di segmen Frequent dengan support sebesar 12,0%.
- **Pola yang stabil:** Pasangan cake tin dan storage tin tetap muncul secara konsisten di keempat segmen yang dianalisis meskipun sebagian kategori produk diubah secara acak.

## Tahapan analisis

1. **EDA:** Memeriksa missing values, pembatalan, data duplikat, transaksi guest, dan pola waktu.
2. **Preprocessing:** Membersihkan data, mengekstraksi kategori produk, dan membentuk fitur RFM.
3. **Segmentasi pelanggan:** Mengelompokkan pelanggan menjadi lima segmen menggunakan K-Means.
4. **Association rule mining:** Membentuk association rules untuk setiap segmen menggunakan FP-Growth.
5. **Anomaly detection:** Mendeteksi rules yang anomali menggunakan Isolation Forest dan LOF, kemudian menjelaskan hasil Isolation Forest menggunakan SHAP.

## Cara menjalankan

Clone repositori ini terlebih dahulu:

```bash
git clone https://github.com/wahyuhiddayat/anomaly-detection-in-customer-purchasing-pattern.git
cd anomaly-detection-in-customer-purchasing-pattern
```

### Denah toko

Denah toko dapat dibuka [secara online](https://wahyuhiddayat.github.io/anomaly-detection-in-customer-purchasing-pattern/dashboard/) atau melalui `dashboard/index.html` di browser tanpa server dan instalasi tambahan. Halaman ini tersedia dalam bahasa Indonesia dan Inggris.

### Notebook

Notebook menggunakan Python 3.11. Instal library yang diperlukan, kemudian jalankan seluruh cell di `notebook/anomaly_detection.ipynb`. Prosesnya membutuhkan waktu sekitar 3 menit.

```bash
pip install -r requirements.txt
```

## Isi folder

| Folder | Isi |
|---|---|
| `notebook/` | Notebook analisis dan versi HTML yang dapat dibuka di browser tanpa Jupyter |
| `data/` | Dataset asli (`online_retail.xlsx`) |
| `data/categories/` | Kamus kategori (`dictionary.csv`), koreksinya (`corrections.csv`), usulan koreksi dari LLM (`llm_review.csv`), dan kategori akhir setiap produk (`product_categories.csv`) |
| `dashboard/` | Denah toko interaktif beserta skrip untuk memperbarui datanya |
| `paper/` | Paper (`main.pdf`) beserta sumber LaTeX dan gambarnya |
| `deck/` | Slide presentasi (`anomaly_detection.pdf`) |

## Keterbatasan

- Dataset tidak memiliki label anomali sehingga akurasi deteksi tidak dapat dihitung. Rules yang terdeteksi sebagai anomali juga tidak selalu menunjukkan kesalahan atau penipuan.
- Kategori produk dibentuk menggunakan kamus dan koreksi dengan bantuan LLM. Hasilnya belum diperiksa secara manual untuk setiap produk.
- Segmen Loyal hanya terdiri dari 19 pelanggan sehingga hasilnya tidak dapat digeneralisasi.
- Pengaruh rekomendasi produk terhadap penjualan belum diuji.

## Dataset

Proyek ini menggunakan dataset [Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) dari UCI Machine Learning Repository. Dataset tersebut memuat 541.909 baris transaksi dari 1 Desember 2010 hingga 9 Desember 2011.

## Anggota

Proyek ini dikerjakan secara berkelompok pada mata kuliah Penambangan Data, Fakultas Ilmu Komputer Universitas Indonesia, semester genap 2024/2025:

- Ariana Nurlayla Syabandini
- Lucinda Laurent
- Rayhan Adhisworo Jardine Hidayat
- Syahrul Apriansyah
- Wahyu Hidayat
