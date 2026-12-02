"""
Analisis tambahan untuk jurnal ARIMA vs LSTM cabai rawit merah.
Menjalankan saran revisi yang membutuhkan data asli (tidak dapat dihitung tanpa deret PIHPS):

  1. KPSS + ADF, ARIMA(p,1,q), pemilihan orde AIC vs BIC, cek invertibilitas MA
  2. Pembanding: naif, naif+drift, ETS (Holt)
  3. Evaluasi rolling-origin (expanding window), horizon h = 1..4
  4. Metrik: RMSE, MAE, MAPE, RMSE relatif, MASE, hit rate lonjakan, loss asimetris
  5. Uji Diebold-Mariano dengan koreksi Harvey-Leybourne-Newbold (HAC untuk h > 1)
  6. Selisih minimum yang terdeteksi (daya ~80%) dan CI bootstrap blok untuk selisih RMSE
  7. (Opsional, butuh TensorFlow) pencarian kecil LSTM atas jendela/unit, divalidasi deret waktu

Pemakaian:
    pip install numpy pandas scipy statsmodels            # + tensorflow bila ingin LSTM
    python analisis_tambahan.py --csv harga_mingguan.csv --col harga [--lstm]

CSV: satu baris per minggu, urut waktu, kolom harga (Rp/kg). Pembagian 80/20 sama dengan naskah.
Semua angka yang dicetak harus Anda salin sendiri ke naskah setelah diperiksa.
"""
import argparse
import warnings
import numpy as np
from scipy import stats

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- metrik
def rmse(e): return float(np.sqrt(np.mean(np.square(e))))
def mae(e): return float(np.mean(np.abs(e)))
def mape(y, f): return float(np.mean(np.abs((y - f) / y)) * 100)


def mase(y, f, y_train, m=1):
    scale = np.mean(np.abs(np.diff(y_train, n=m)))
    return float(np.mean(np.abs(y - f)) / scale)


def spike_hit_rate(y, f, y_prev, thr=0.05):
    """Dari minggu dengan kenaikan aktual > thr, berapa persen yang juga diramalkan naik > thr."""
    act = (y - y_prev) / y_prev > thr
    pred = (f - y_prev) / y_prev > thr
    return float(pred[act].mean()) if act.any() else float("nan")


def asym_loss(e, under_weight=2.0):
    """e = ramalan - aktual. Meramal terlalu rendah (e < 0) dihukum under_weight kali lipat."""
    w = np.where(e < 0, under_weight, 1.0)
    return float(np.mean(w * e ** 2))


# ---------------------------------------------------------------- Diebold-Mariano
def newey_west_var(d, lag):
    n = len(d)
    dc = d - d.mean()
    g0 = np.dot(dc, dc) / n
    v = g0
    for k in range(1, lag + 1):
        gk = np.dot(dc[k:], dc[:-k]) / n
        v += 2 * (1 - k / (lag + 1)) * gk
    return v


def dm_test(e1, e2, h=1):
    """DM pada loss kuadrat, koreksi HLN, acuan t(n-1). Positif => model 2 lebih baik."""
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    n = len(d)
    var = newey_west_var(d, h - 1) if h > 1 else d.var(ddof=0)
    dm = d.mean() / np.sqrt(var / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))
    return float(stat), float(p), float(d.mean()), float(np.sqrt(var / n))


def min_detectable_rmse_gap(mse_ref, se_d, n, alpha=0.05, power=0.8):
    """Selisih MSE minimum yang terdeteksi, dan persentase penurunan RMSE yang setara."""
    z = stats.t.ppf(1 - alpha / 2, n - 1) + stats.t.ppf(power, n - 1)
    gap = z * se_d
    new_rmse = np.sqrt(max(mse_ref - gap, 0))
    return float(gap), float((1 - new_rmse / np.sqrt(mse_ref)) * 100)


def block_bootstrap_rmse_diff(e1, e2, block=4, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(e1)
    nb = int(np.ceil(n / block))
    out = []
    for _ in range(B):
        st = rng.integers(0, n - block + 1, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in st])[:n]
        out.append(rmse(e1[idx]) - rmse(e2[idx]))
    return np.percentile(out, [2.5, 97.5])


# ---------------------------------------------------------------- model statistik
def stationarity(train):
    from statsmodels.tsa.stattools import adfuller, kpss
    adf_p = adfuller(train, autolag="AIC")[1]
    kpss_p = kpss(train, regression="c", nlags="auto")[1]
    print(f"ADF p={adf_p:.3f} (H0: akar unit)  |  KPSS p={kpss_p:.3f} (H0: stasioner)")
    return adf_p, kpss_p


def ma_invertible(res):
    """True bila semua akar polinomial MA berada di luar lingkaran satuan."""
    roots = res.maroots
    return bool(len(roots) == 0 or np.all(np.abs(roots) > 1.0))


def grid_arima(train, d, pmax=5, qmax=5):
    from statsmodels.tsa.arima.model import ARIMA
    rows = []
    for p in range(pmax + 1):
        for q in range(qmax + 1):
            try:
                r = ARIMA(train, order=(p, d, q), trend="c" if d == 0 else "n").fit()
                rows.append((p, q, r.aic, r.bic, ma_invertible(r)))
            except Exception:
                continue
    return rows


def show_grid(rows, d):
    print(f"\nARIMA(p,{d},q): 5 terbaik menurut AIC")
    for p, q, a, b, inv in sorted(rows, key=lambda r: r[2])[:5]:
        print(f"  ({p},{d},{q}) AIC={a:.1f} BIC={b:.1f} MA-invertibel={inv}")
    p, q, a, b, inv = min(rows, key=lambda r: r[3])
    print(f"  Pilihan BIC: ({p},{d},{q}) AIC={a:.1f} BIC={b:.1f} MA-invertibel={inv}")


# ---------------------------------------------------------------- rolling-origin
def rolling_forecasts(y, n_train, h_max, fit_predict, refit_every=1):
    """Kembalikan dict h -> (aktual, ramalan) untuk origin yang bergerak maju."""
    out = {h: ([], []) for h in range(1, h_max + 1)}
    for t in range(n_train, len(y)):
        hs = min(h_max, len(y) - t)
        fc = fit_predict(y[:t], hs)
        for h in range(1, hs + 1):
            out[h][0].append(y[t + h - 1])
            out[h][1].append(fc[h - 1])
    return {h: (np.array(a), np.array(f)) for h, (a, f) in out.items()}


def fp_naive(hist, hs): return np.repeat(hist[-1], hs)


def fp_drift(hist, hs):
    slope = (hist[-1] - hist[0]) / (len(hist) - 1)
    return hist[-1] + slope * np.arange(1, hs + 1)


def make_fp_arima(order, trend):
    from statsmodels.tsa.arima.model import ARIMA

    def fp(hist, hs):
        try:
            return ARIMA(hist, order=order, trend=trend).fit().forecast(hs)
        except Exception:
            return np.repeat(hist[-1], hs)
    return fp


def fp_holt(hist, hs):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    return ExponentialSmoothing(hist, trend="add", damped_trend=True).fit().forecast(hs)


# ---------------------------------------------------------------- LSTM (opsional)
def lstm_forecaster(window, units, seed=0, epochs=300, patience=20):
    import tensorflow as tf

    def fp(hist, hs):
        tf.keras.utils.set_random_seed(seed)
        lo, hi = hist.min(), hist.max()
        z = (hist - lo) / (hi - lo)
        X = np.array([z[i:i + window] for i in range(len(z) - window)])[..., None]
        Y = z[window:]
        m = tf.keras.Sequential([
            tf.keras.layers.LSTM(units[0], return_sequences=True, input_shape=(window, 1)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.LSTM(units[1]), tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(1)])
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
        m.fit(X, Y, epochs=epochs, batch_size=16, validation_split=0.1, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True)])
        buf, res = list(z[-window:]), []
        for _ in range(hs):
            nxt = float(m.predict(np.array(buf[-window:])[None, :, None], verbose=0)[0, 0])
            res.append(nxt); buf.append(nxt)
        return lo + np.array(res) * (hi - lo)
    return fp


# ---------------------------------------------------------------- main
def report(name, y_true, y_hat, y_train, y_prev):
    e = y_hat - y_true
    print(f"  {name:<22} RMSE={rmse(e):8.0f} MAE={mae(e):8.0f} MAPE={mape(y_true, y_hat):5.2f}% "
          f"RMSE-rel={rmse(e) / y_true.mean() * 100:5.2f}% MASE={mase(y_true, y_hat, y_train):5.2f} "
          f"hit-lonjakan={spike_hit_rate(y_true, y_hat, y_prev):4.2f} loss-asim={asym_loss(e):.3e}")


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--col", default="harga")
    ap.add_argument("--hmax", type=int, default=4)
    ap.add_argument("--lstm", action="store_true")
    a = ap.parse_args()

    y = pd.read_csv(a.csv)[a.col].astype(float).values
    n_train = int(0.8 * len(y))                    # 162 dari 203, sama dengan naskah
    train = y[:n_train]
    print(f"n={len(y)}  latih={n_train}  uji={len(y) - n_train}")

    stationarity(train)
    g0, g1 = grid_arima(train, 0), grid_arima(train, 1)
    show_grid(g0, 0); show_grid(g1, 1)

    models = {
        "Naif": fp_naive, "Naif+drift": fp_drift, "Holt (redaman)": fp_holt,
        "ARIMA(3,0,5)": make_fp_arima((3, 0, 5), "c"),
    }
    best1 = min(g1, key=lambda r: r[3])
    models[f"ARIMA({best1[0]},1,{best1[1]}) BIC"] = make_fp_arima((best1[0], 1, best1[1]), "n")
    if a.lstm:
        for w in (4, 8, 12, 24):
            models[f"LSTM w={w}"] = lstm_forecaster(w, (64, 32))

    res = {k: rolling_forecasts(y, n_train, a.hmax, f) for k, f in models.items()}

    for h in range(1, a.hmax + 1):
        print(f"\n=== Horizon h={h} (rolling-origin, expanding window) ===")
        for k in models:
            yt, yh = res[k][h]
            y_prev = np.array([y[n_train + i - 1] for i in range(len(yt))])  # nilai terakhir teramati saat origin
            report(k, yt, yh, train, y_prev)
        ref = "ARIMA(3,0,5)"
        for k in models:
            if k == ref:
                continue
            e_ref = res[ref][h][1] - res[ref][h][0]
            e_k = res[k][h][1] - res[k][h][0]
            s, p, dbar, se = dm_test(e_ref, e_k, h)
            gap, pct = min_detectable_rmse_gap(np.mean(e_ref ** 2), se, len(e_ref))
            lo, hi = block_bootstrap_rmse_diff(e_ref, e_k)
            print(f"  DM {ref} vs {k:<22} stat={s:6.2f} p={p:5.3f} | selisih RMSE 95% CI [{lo:7.0f},{hi:7.0f}] "
                  f"| selisih minimum terdeteksi ~{pct:4.1f}% RMSE")


if __name__ == "__main__":
    main()
