# Informasi

Data dan kode pendukung naskah **"ARIMA versus LSTM untuk peramalan harga cabai rawit merah sebagai komoditas pendorong inflasi"**.

## Sumber data

- Harga rata-rata mingguan per kilogram cabai rawit merah di pasar tradisional, deret nasional (baris "Semua Provinsi").
- Sumber: Pusat Informasi Harga Pangan Strategis (PIHPS) Nasional, Bank Indonesia (https://www.bi.go.id/hargapangan).
- Diunduh pada 23 November 2026.
- Data harian hari kerja (1.016 observasi, 2 Januari 2023 sampai 23 November 2026) dirata-ratakan per minggu kalender (Senin sampai Minggu). Minggu terakhir yang belum lengkap dibuang, sehingga tersisa 203 minggu.
- Pembagian data kronologis: 80 persen latih (162 minggu) dan 20 persen uji (41 minggu).

## Isi repositori

| File | Keterangan |
|---|---|
| `harga_mingguan.csv` | Deret mingguan hasil agregasi (203 baris). Kolom `minggu_berakhir` (tanggal Minggu penutup minggu) dan `harga` (Rp per kg). |
| `Tabel Harga Berdasarkan Komoditas.xlsx` | Data mentah PIHPS periode 2023 sampai 2024. |
| `Tabel Harga Berdasarkan Komoditas (1).xlsx` | Data mentah PIHPS periode 2025 sampai 23 November 2026. |
| `analisis_tambahan.py` | Analisis ketahanan: uji KPSS dan ADF, pencarian orde ARIMA (AIC dan BIC), pembanding naif, naif dengan drift dan Holt, evaluasi jendela bergulir (rolling-origin) untuk horizon 1 sampai 4 minggu, MASE, ketepatan mendeteksi lonjakan, loss asimetris, uji Diebold–Mariano, dan bootstrap blok. |
| [ISI: nama file skrip ARIMA dan LSTM utama] | Skrip yang menghasilkan Tabel 3 sampai Tabel 5 pada naskah. |

## Cara menjalankan analisis tambahan

Butuh Python 3 dengan paket `numpy`, `pandas`, `scipy`, dan `statsmodels`.

```
pip install numpy pandas scipy statsmodels
python analisis_tambahan.py --csv harga_mingguan.csv --col harga
```

Atau jalankan di Google Colab: unggah `harga_mingguan.csv` dan `analisis_tambahan.py`, lalu jalankan `!python analisis_tambahan.py --csv harga_mingguan.csv --col harga`.

Menjalankan bagian LSTM pada skrip tambahan membutuhkan TensorFlow dan opsi `--lstm`.

## Catatan

- Peringatan konvergensi dari `statsmodels` pada orde rata-rata bergerak tinggi adalah hal yang wajar; hasil orde terpilih sama dengan yang dilaporkan pada naskah.
- Hasil jaringan LSTM bergantung pada nilai awal acak, sehingga angkanya dapat sedikit berbeda antarpelatihan.

## Kontak

[ISI: nama dan email penulis korespondensi]
