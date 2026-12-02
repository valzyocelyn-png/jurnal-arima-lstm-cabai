"""
Analisis utama naskah: ARIMA vs LSTM untuk harga mingguan cabai rawit merah.
Menghasilkan angka untuk Tabel 3 (kandidat ARIMA), uji ADF dan Ljung-Box, Tabel 4 (akurasi),
Tabel 5 (rezim tenang/bergejolak), sebaran lima pelatihan LSTM, dan uji Diebold-Mariano.

Mengikuti Bagian 2.2-2.5 naskah:
  - pembagian kronologis 80% latih / 20% uji (162 / 41 minggu)
  - ARIMA(p,0,q) nonmusiman, grid p,q = 0..5, kemungkinan maksimum, dipilih menurut AIC;
    parameter dijaga tetap, harga teramati ditambahkan ke riwayat tiap minggu uji (satu langkah)
  - LSTM: jendela 12 minggu, LSTM(64)-dropout 0,2-LSTM(32)-dropout 0,2-Dense(16,ReLU)-Dense(1),
    Adam 0,001, loss MSE, batch 16, maks 300 epoch, early stopping patience 20 (bobot terbaik
    dipulihkan), validasi = 10% terakhir sampel latih, normalisasi min-maks dari data latih saja,
    lima pelatihan dengan seed berbeda lalu peramalan dirata-ratakan
  - uji Diebold-Mariano galat kuadrat dengan koreksi Harvey-Leybourne-Newbold, acuan t(n-1)

Pemakaian:
    pip install numpy pandas scipy statsmodels tensorflow
    python analisis_utama_arima_lstm.py --csv harga_mingguan.csv --col harga

Opsi: --skip-lstm (lewati LSTM), --seeds 42 43 44 45 46, --outdir hasil

CATATAN JUJUR: skrip ini ditulis ulang dari uraian Metode naskah dan belum pernah dijalankan oleh
penulisnya dengan TensorFlow/statsmodels. Hasil ARIMA seharusnya sangat dekat dengan Tabel 3-4,
tetapi hasil LSTM dapat berbeda sedikit karena nilai awal acak dan versi TensorFlow. Bila angka
berbeda dari naskah, angka naskah harus diganti dengan angka dari skrip yang Anda unggah.
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")


# ------------------------------------------------------------------ metrik
def rmse(e): return float(np.sqrt(np.mean(np.square(e))))
def mae(e): return float(np.mean(np.abs(e)))
def mape(y, f): return float(np.mean(np.abs((y - f) / y)) * 100)


def dm_test(e1, e2):
    """DM satu langkah pada galat kuadrat, koreksi HLN, acuan t(n-1).
    Statistik negatif menguntungkan model 1, positif menguntungkan model 2."""
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    n = len(d)
    stat = d.mean() / np.sqrt(d.var(ddof=0) / n) * np.sqrt((n - 1) / n)
    p = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))
    return float(stat), float(p)


# ------------------------------------------------------------------ ARIMA
def arima_grid(train, pmax=5, qmax=5):
    from statsmodels.tsa.arima.model import ARIMA
    rows = []
    for p in range(pmax + 1):
        for q in range(qmax + 1):
            try:
                r = ARIMA(train, order=(p, 0, q), trend="c").fit()
                rows.append(dict(p=p, q=q, AIC=r.aic, BIC=r.bic))
            except Exception:
                continue
    return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)


def arima_fixed_params_forecast(y, ntr, p, q):
    """Estimasi pada data latih, parameter dijaga tetap, ramalan satu langkah untuk minggu uji."""
    from statsmodels.tsa.arima.model import ARIMA
    res = ARIMA(y[:ntr], order=(p, 0, q), trend="c").fit()
    applied = res.apply(y)                       # filter seluruh deret dengan parameter tetap
    return res, np.asarray(applied.fittedvalues)[ntr:]


# ------------------------------------------------------------------ LSTM
def make_windows(z, window):
    X = np.array([z[i:i + window] for i in range(len(z) - window)])[..., None]
    Y = z[window:]
    return X, Y


def lstm_forecast(y, ntr, seed, window=12):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    lo, hi = y[:ntr].min(), y[:ntr].max()        # min-maks hanya dari data latih
    z = (y - lo) / (hi - lo)
    X, Y = make_windows(z[:ntr], window)         # 150 sampel latih
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(window, 1)),
        tf.keras.layers.LSTM(64, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)
    t0 = time.time()
    h = model.fit(X, Y, epochs=300, batch_size=16, validation_split=0.1, verbose=0, callbacks=[es])
    secs = time.time() - t0
    Xt = np.array([z[t - window:t] for t in range(ntr, len(y))])[..., None]   # riwayat teramati
    pred = model.predict(Xt, verbose=0).ravel() * (hi - lo) + lo
    best_epoch = int(np.argmin(h.history["val_loss"])) + 1
    info = dict(seed=seed, epochs=len(h.history["loss"]), best_epoch=best_epoch,
                best_val_loss=float(np.min(h.history["val_loss"])), seconds=secs)
    return pred, info


# ------------------------------------------------------------------ rezim harga (Tabel 5)
def regime_masks(y, ntr):
    """Tenang/bergejolak menurut |perubahan mingguan| relatif terhadap median set latih."""
    pct = np.abs(np.diff(y) / y[:-1]) * 100        # pct[t-1] = |perubahan| menuju minggu t
    thr = float(np.median(pct[:ntr - 1]))
    test_pct = pct[ntr - 1:]
    return thr, test_pct <= thr, test_pct > thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--col", default="harga")
    ap.add_argument("--skip-lstm", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--outdir", default="hasil")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    y = pd.read_csv(a.csv)[a.col].astype(float).values
    n = len(y)
    ntr = int(0.8 * n)
    test = y[ntr:]
    print(f"n={n}  latih={ntr}  uji={n - ntr}")
    print(f"rata-rata uji={test.mean():.0f}  rata-rata latih={y[:ntr].mean():.0f}")

    # ---- ADF
    from statsmodels.tsa.stattools import adfuller
    print(f"\nADF deret latih: p = {adfuller(y[:ntr], autolag='AIC')[1]:.3f}")

    # ---- Tabel 3
    t0 = time.time()
    grid = arima_grid(y[:ntr])
    t_grid = time.time() - t0
    tab3 = grid.head(5)
    print("\nTABEL 3 - lima kandidat ARIMA terbaik menurut AIC")
    print(tab3.round(1).to_string(index=False))
    best = grid.iloc[0]
    p, q = int(best.p), int(best.q)
    print(f"Pilihan AIC: ARIMA({p},0,{q}); pilihan BIC seluruh grid: "
          f"ARIMA({int(grid.loc[grid.BIC.idxmin(), 'p'])},0,{int(grid.loc[grid.BIC.idxmin(), 'q'])})")
    tab3.to_csv(f"{a.outdir}/tabel3_kandidat_arima.csv", index=False)

    # ---- model terpilih, koefisien, Ljung-Box
    from statsmodels.stats.diagnostic import acorr_ljungbox
    t0 = time.time()
    res, f_arima = arima_fixed_params_forecast(y, ntr, p, q)
    t_arima = time.time() - t0 + t_grid
    print("\nKoefisien (galat baku):")
    for name, v, se in zip(res.param_names, res.params, res.bse):
        print(f"  {name:<10} {v:12.3f} ({se:.3f})")
    lb = acorr_ljungbox(res.resid, lags=[10, 20], model_df=p + q)
    print("Ljung-Box (df disesuaikan p+q):")
    print(lb.round(3).to_string())

    # ---- Naif dan ARIMA
    f_naive = y[ntr - 1:-1]
    fc = {"Naif (minggu sebelumnya)": f_naive, f"ARIMA({p},0,{q})": f_arima}

    # ---- LSTM
    infos = []
    if not a.skip_lstm:
        preds = []
        for s in a.seeds:
            pr, info = lstm_forecast(y, ntr, s)
            preds.append(pr)
            infos.append(info)
            print(f"  LSTM seed {s}: RMSE={rmse(pr - test):.0f}  epoch={info['epochs']} "
                  f"(terbaik {info['best_epoch']})  val_loss={info['best_val_loss']:.4f}  {info['seconds']:.0f} dtk")
        preds = np.array(preds)
        fc["LSTM (rata-rata pelatihan)"] = preds.mean(axis=0)
        seed_rmse = np.array([rmse(pr - test) for pr in preds])
        print(f"\nRMSE per pelatihan: rata-rata={seed_rmse.mean():.0f} sd={seed_rmse.std(ddof=1):.0f}; "
              f"lebih baik dari ARIMA pada {int((seed_rmse < rmse(f_arima - test)).sum())} dari {len(seed_rmse)}")
        pd.DataFrame(infos).to_csv(f"{a.outdir}/lstm_pelatihan.csv", index=False)

    # ---- Tabel 4
    rows = []
    for name, f in fc.items():
        e = f - test
        rows.append(dict(Model=name, RMSE=rmse(e), MAE=mae(e), MAPE=mape(test, f),
                         RMSE_relatif_persen=rmse(e) / test.mean() * 100))
    tab4 = pd.DataFrame(rows)
    print("\nTABEL 4 - akurasi di luar sampel")
    print(tab4.round(2).to_string(index=False))
    tab4.to_csv(f"{a.outdir}/tabel4_akurasi.csv", index=False)
    print(f"Waktu komputasi ARIMA (grid + estimasi): {t_arima:.1f} dtk")
    if infos:
        print(f"Waktu komputasi LSTM (total {len(infos)} pelatihan): {sum(i['seconds'] for i in infos):.0f} dtk")

    # ---- Tabel 5
    thr, calm, vol = regime_masks(y, ntr)
    print(f"\nTABEL 5 - ambang median latih = {thr:.1f}% ; minggu tenang={int(calm.sum())}, bergejolak={int(vol.sum())}")
    r5 = []
    for name, f in fc.items():
        e = f - test
        r5.append(dict(Model=name, RMSE_tenang=rmse(e[calm]), RMSE_bergejolak=rmse(e[vol]),
                       galat_rata_rata=float(e.mean())))
    tab5 = pd.DataFrame(r5)
    print(tab5.round(0).to_string(index=False))
    tab5.to_csv(f"{a.outdir}/tabel5_rezim.csv", index=False)

    # ---- DM
    names = list(fc)
    print("\nUJI DIEBOLD-MARIANO (galat kuadrat, HLN, t(n-1); negatif = model pertama lebih baik)")
    pairs = [(names[1], names[0])]
    if len(names) > 2:
        pairs += [(names[1], names[2]), (names[2], names[0])]
    for m1, m2 in pairs:
        s, pv = dm_test(fc[m1] - test, fc[m2] - test)
        print(f"  {m1} vs {m2}: stat={s:.2f}  p={pv:.3f}")

    pd.DataFrame({"minggu": np.arange(ntr + 1, n + 1), "aktual": test,
                  **{k: v for k, v in fc.items()}}).to_csv(f"{a.outdir}/ramalan_uji.csv", index=False)
    print(f"\nSemua tabel disimpan di folder '{a.outdir}'.")


if __name__ == "__main__":
    main()
