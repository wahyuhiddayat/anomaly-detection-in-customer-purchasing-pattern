# Anomaly Detection in Customer Purchasing Patterns

Proyek ini bertujuan untuk mengidentifikasi pola pembelian yang tidak lazim pada data transaksi toko online di Inggris. Pelanggan dikelompokkan menggunakan RFM dan K-Means, kemudian pola pembelian pada setiap segmen ditemukan menggunakan FP-Growth. Association rules yang dihasilkan dianalisis menggunakan Isolation Forest dan Local Outlier Factor (LOF) untuk mendeteksi pola yang menyimpang.

Proyek ini dikerjakan secara berkelompok pada mata kuliah Penambangan Data, Fasilkom UI:

- Ariana Nurlayla Syabandini
- Lucinda Laurent
- Rayhan Adhisworo Jardine Hidayat
- Syahrul Apriansyah
- Wahyu Hidayat

## Alur

1. **EDA**: missing values, pembatalan, duplikat, transaksi guest, dan pola waktu.
2. **Preprocessing**: cleaning, ekstraksi kategori produk, dan fitur RFM.
3. **Segmentasi pelanggan**: K-Means dengan lima segmen.
4. **Association rule mining**: FP-Growth per segmen.
5. **Anomaly detection**: Isolation Forest, LOF, dan SHAP.

## Hasil

| Segmen | Pelanggan | Rules | Rules valid |
|---|---:|---:|---:|
| Casual Buyers | 2.929 | 177 | 100% |
| Inactive Customers | 1.062 | 138 | 95% |
| Frequent Mid-to-High Value | 306 | 136 | 96% |
| Loyal High-Value | 19 | 824 | 89% |
| VIP/Wholesale | 3 | - | - |

Rules dinyatakan valid apabila tetap memiliki lift minimal 1,2 pada pelanggan yang tidak digunakan dalam pembentukan rules. Association rules tidak dibentuk untuk segmen VIP karena hanya terdiri dari 3 pelanggan.

Beberapa pasangan produk yang sering dibeli bersamaan adalah doily dan cake case, hand warmer dan hot water bottle, serta cake tin dan storage tin.

## Cara menjalankan

Notebook ini menggunakan Python 3.11.

1. Install library:

   ```bash
   pip install -r requirements.txt
   ```

2. Jika `data/online_retail.xlsx` belum tersedia, unduh dataset [Online Retail dari UCI](https://archive.ics.uci.edu/dataset/352/online+retail) dan simpan dengan nama tersebut.

3. Jalankan seluruh cell di `notebook/anomaly_detection.ipynb` (sekitar 3 menit).

## Isi folder

| Folder | Isi |
|---|---|
| `notebook/` | Notebook analisis (`anomaly_detection.ipynb`) dan versi HTML yang dapat dibaca di browser |
| `data/` | Dataset asli (`online_retail.xlsx`) |
| `data/categories/` | Kamus kategori (`dictionary.csv`), koreksinya (`corrections.csv`), usulan koreksi dari LLM (`llm_review.csv`), dan kategori akhir setiap produk (`product_categories.csv`) |
| `dashboard/` | Denah toko interaktif yang dapat dibuka melalui `index.html` |
| `paper/` | Paper (`main.pdf`) beserta sumber LaTeX dan gambarnya |
| `deck/` | Slide presentasi (`anomaly_detection.pdf`) |

Versi HTML notebook dapat dibuat ulang dari folder `notebook/`:

```bash
jupyter nbconvert --to html --embed-images anomaly_detection.ipynb
```

## Keterbatasan

- Dataset tidak memiliki label anomali sehingga akurasi deteksi tidak dapat dihitung. Rules yang terdeteksi sebagai anomali juga tidak selalu menunjukkan kesalahan atau penipuan.
- Kategori produk dibentuk menggunakan kamus dan koreksi dengan bantuan LLM. Hasilnya belum diperiksa secara manual untuk setiap produk.
- Segmen Loyal hanya terdiri dari 19 pelanggan sehingga hasilnya tidak dapat digeneralisasi.
- Pengaruh rekomendasi produk terhadap penjualan belum diuji.
