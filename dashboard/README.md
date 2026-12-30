# Halaman Denah Toko

## Tujuan

Halaman ini merupakan tahap deployment dari proyek anomaly detection. Pembaca yang tidak mengikuti analisis dapat melihat tiga hal secara berurutan: siapa pelanggannya, produk apa yang mereka beli bersama, dan pasangan mana yang anomali.

## Isi halaman

1. **Denah.** Sebanyak 100 kategori produk ditempatkan pada rak yang tetap. Pilihan segmen hanya mengubah jalur dan pembeli. Saat halaman dibuka, pasangan yang anomali pada segmen Casual langsung terlihat.
2. **Rincian.** Teks di samping denah menampilkan profil segmen, pasangan suatu produk, atau rincian satu pasangan beserta saran penggunaannya.
3. **Tabel perbandingan.** Tabel memuat 29 pasangan yang anomali pada setidaknya satu segmen. Kuning menandai pasangan anomali, sedangkan angka abu-abu tidak memenuhi batas minimum.
4. **Direktori.** Daftar 100 produk dapat digunakan dengan keyboard sebagai pengganti klik pada denah.
5. **Metode dan batasan.** Bagian ini memuat tautan ke notebook versi HTML dan paper.

## Navigasi

- Pilihan segmen, produk, dan pasangan disimpan di alamat halaman, misalnya `#inactive/teacup`. Alamat tersebut dapat dibagikan, dan tombol Back pada browser mengembalikan pilihan sebelumnya.
- Mengganti segmen tidak menutup pasangan atau produk yang sedang dibuka. Menekan segmen yang sama akan kembali ke ringkasannya.
- Mengarahkan kursor ke pasangan di daftar hanya menampilkan jalur pasangan tersebut. Saat pasangan dibuka, rak lain memudar.
- Tombol Esc menutup rincian. Jika rincian dibuka dari tabel atau direktori, halaman kembali ke posisi tersebut setelah rincian ditutup.
- Pada HP, ketukan pertama mendekatkan denah dan ketukan berikutnya memilih produk.

## Aturan teks

- Judul menyebut isi bagian secara langsung, tanpa slogan.
- Setiap informasi ditulis satu kali. Arti warna dan simbol dijelaskan melalui legenda.
- Keterangan tentang data dan metode ditempatkan di bagian akhir halaman.

## Aturan data

- Satu orang pada jalur mewakili 1% invoice yang memuat kedua produk.
- Status **Anomali** diberikan jika salah satu arah rule ditandai oleh Isolation Forest dan LOF.
- Alasan status ditentukan berdasarkan nilai SHAP pada Isolation Forest. Pasangan dapat ditandai karena lebih sering dibeli bersama atau berkaitan lebih erat dibandingkan median segmen.
- Status **Tidak memenuhi batas minimum** berarti pasangan tidak memenuhi support 3%, confidence 30%, atau lift 1,5. Angkanya tetap ditampilkan.
- Saran bundling hanya diberikan untuk pasangan normal yang muncul pada setidaknya 90% dari 30 pengacakan kategori.
- Susunan rak adalah ilustrasi karena toko berjualan secara online.
- Segmen VIP tidak ditampilkan karena hanya berisi 3 pelanggan.

## Berkas

| Berkas | Isi |
|---|---|
| `index.html`, `style.css` | Struktur dan tampilan |
| `preview.webp` | Gambar pratinjau untuk README utama |
| `js/app.js` | Teks dua bahasa, panel, tabel, dan direktori |
| `js/shop.js` | Gambar denah, jalur, pembeli, dan kamera |
| `js/products.js` | Nama, posisi, dan gambar 100 produk |
| `js/pairs.js` | Data hasil notebook |
| `export_data.py` | Membuat ulang `js/pairs.js` dari notebook |

Halaman dapat dibuka langsung tanpa server. Jika notebook berubah, jalankan `python3 export_data.py` dari folder ini.
