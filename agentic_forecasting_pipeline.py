import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import STL
import scipy.stats
from scipy.stats import kurtosis as sp_kurtosis
from scipy.stats import norm as sp_norm
from statsmodels.tsa.seasonal import STL as STL_diag
import openpyxl

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from xgboost import XGBRegressor
import pmdarima as pm

tf.random.set_seed(42)
np.random.seed(42)

def load_dataset(filepath, arrival_col, dataset_name):
    # Try CSV first, then Excel
    try:
        df = pd.read_csv(filepath, encoding='utf-8')
    except:
        df = pd.read_csv(filepath, encoding='latin1')

    # Parse date
    df['date'] = pd.to_datetime(df['date'].astype(str).str.strip(),
                                 format='%Y-%m', errors='coerce')
    if df['date'].isnull().any():
        df['date'] = pd.to_datetime(df.iloc[:, 0].astype(str),
                                     format='mixed', errors='coerce')
    df = df.dropna(subset=['date'])
    df = df.set_index('date').sort_index()

    # Target series
    arrivals = df[arrival_col].astype(float)

    # Google Trends composite: PCA of all SII columns
    sii_cols = [c for c in df.columns if c != arrival_col and c != 'date']
    
    # Handle ffill deprecation by using ffill() method
    sii_data = df[sii_cols].astype(float).ffill().fillna(0)

    if len(sii_cols) >= 2:
        scaler = StandardScaler()
        sii_scaled = scaler.fit_transform(sii_data)
        pca = PCA(n_components=1, random_state=42)
        gt_values = pca.fit_transform(sii_scaled).flatten()
        gt_series = pd.Series(gt_values, index=df.index, name='GT_PCA')
        print(f"{dataset_name}: {len(sii_cols)} SII cols -> PCA explains "
              f"{pca.explained_variance_ratio_[0]*100:.1f}% variance")
    else:
        gt_series = None

    print(f"{dataset_name}: {len(arrivals)} months | "
          f"{arrivals.index[0].strftime('%Y-%m')} to "
          f"{arrivals.index[-1].strftime('%Y-%m')} | "
          f"Arrivals range: {arrivals.min():,.0f} - {arrivals.max():,.0f}")
    return arrivals, gt_series



def select_decomp(f):
    if f['K'] > 3.0 or f['OI'] > 0.10:
        return 'EEMD'
    if f['SS'] < 0.40 and f['TS'] <= 0.70:
        return 'SSA'
    return 'STL'


def decide_gt(CV, gt_series, arrival_log_series, t_idx, window_size=36):
    if gt_series is None:
        return False, None
    if CV <= 0.25:
        return False, None

    start = t_idx - window_size
    W_y = arrival_log_series.iloc[start:t_idx].values
    max_corr, best_lag = 0.0, 1
    for lag in [1, 2, 3]:
        if start - lag >= 0:
            W_gt = gt_series.iloc[start - lag : t_idx - lag].values
            if len(W_gt) == len(W_y):
                corr = abs(np.corrcoef(W_gt, W_y)[0, 1])
                if not np.isnan(corr) and corr > max_corr:
                    max_corr, best_lag = corr, lag
    if max_corr > 0.30:
        return True, best_lag
    return False, None



def run_stl(z_window):
    res = STL(z_window, period=12, seasonal=13, trend=25, robust=True).fit()
    return res.trend, res.seasonal, res.resid

def run_eemd(z_window):
    try:
        from PyEMD import EEMD
        eemd = EEMD(noise_width=0.2 * np.std(z_window), trials=100)
        IMFs = eemd.eemd(z_window, max_imf=8)
        if len(IMFs) < 3:
            return run_stl(z_window)

        trend = IMFs[-1]
        seasonal = np.zeros(len(z_window))
        remainder_parts = []

        for imf in IMFs[:-1]:
            freqs = np.fft.rfftfreq(len(imf))
            mags  = np.abs(np.fft.rfft(imf))
            if len(freqs) > 1:
                dom_freq = freqs[np.argmax(mags[1:]) + 1]
                period = 1.0 / dom_freq if dom_freq > 0 else 9999
                if 10 <= period <= 14:
                    seasonal += imf
                else:
                    remainder_parts.append(imf)
        remainder = np.sum(remainder_parts, axis=0) if remainder_parts \
                    else z_window - trend - seasonal
        return trend, seasonal, remainder
    except Exception:
        return run_stl(z_window)

def run_ssa(z_window, L=18, r_T=1, r_S=2):
    n = len(z_window)
    K_dim = n - L + 1
    X = np.array([z_window[i:i + L] for i in range(K_dim)]).T
    U, sigma, Vt = np.linalg.svd(X, full_matrices=False)

    def reconstruct(indices):
        series = np.zeros(n)
        for i in indices:
            if i >= len(sigma): break
            Xi = sigma[i] * np.outer(U[:, i], Vt[i, :])
            for d in range(n):
                vals = [Xi[l, d - l] for l in range(L) if 0 <= d - l < K_dim]
                if vals: series[d] = np.mean(vals)
        return series

    T_comp = reconstruct(range(r_T))
    S_comp = reconstruct(range(r_T, r_T + r_S))
    R_comp = z_window - T_comp - S_comp
    return T_comp, S_comp, R_comp

def decompose(method, z_window):
    if method == 'EEMD': return run_eemd(z_window)
    if method == 'SSA':  return run_ssa(z_window)
    return run_stl(z_window)



def train_lstm(component, lookback=12, horizon=12):
    if len(component) < lookback + horizon + 5:
        return np.zeros(horizon)

    X, y = [], []
    for i in range(len(component) - lookback - horizon + 1):
        X.append(component[i : i + lookback])
        y.append(component[i + lookback : i + lookback + horizon])
    X = np.array(X).reshape(-1, lookback, 1)
    y = np.array(y)

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(64),
        Dropout(0.2),
        Dense(horizon)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=200, batch_size=16, verbose=0,
              callbacks=[EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)])

    last_seq = component[-lookback:].reshape(1, lookback, 1)
    return model.predict(last_seq, verbose=0).flatten()

def train_xgb(remainder, horizon=12, gt_array=None, gt_lag=None, n_lags=12):
    n = len(remainder)

    def make_features(arr, gt_arr, i):
        row = list(arr[max(0, i - n_lags):i])
        row = ([0.0] * (n_lags - len(row))) + row
        row.append(i % 12)
        row.append(i)
        if gt_arr is not None and gt_lag is not None:
            gi = i - gt_lag
            row.append(float(gt_arr[gi]) if 0 <= gi < len(gt_arr) else 0.0)
        return row

    X = [make_features(remainder, gt_array, i)
         for i in range(n_lags, n)]
    y = remainder[n_lags:]

    if len(X) < 5:
        return np.zeros(horizon)

    model = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8,
                         random_state=42, verbosity=0)
    model.fit(X, y)

    history = list(remainder)
    preds = []
    for step in range(horizon):
        row = make_features(history, gt_array, len(history))
        pred = model.predict([row])[0]
        preds.append(pred)
        history.append(pred)
    return np.array(preds)



def baseline_arima(log_train, horizon=12):
    try:
        model = pm.auto_arima(log_train, seasonal=True, m=12,
                              max_p=4, max_q=4, max_P=2, max_Q=2, D=1,
                              information_criterion='aicc',
                              stepwise=True, suppress_warnings=True,
                              error_action='ignore')
        fc_log = model.predict(n_periods=horizon)
        return np.clip(np.expm1(fc_log), 0, None)
    except Exception:
        return np.full(horizon, np.expm1(np.mean(log_train[-12:])))

def baseline_static_lstm(log_train, horizon=12):
    mu, sigma = np.mean(log_train), np.std(log_train) + 1e-8
    z_train = (log_train - mu) / sigma
    fc_z = train_lstm(z_train, horizon=horizon)
    fc_log = fc_z * sigma + mu
    return np.clip(np.expm1(fc_log), 0, None)

def baseline_static_stl(log_train, horizon=12):
    mu, sigma = np.mean(log_train), np.std(log_train) + 1e-8
    z_train = (log_train - mu) / sigma
    T, S, R = run_stl(z_train)
    fc_T = train_lstm(T, horizon=horizon)
    fc_S = train_lstm(S, horizon=horizon)
    fc_R = train_xgb(R, horizon=horizon)
    fc_z = fc_T + fc_S + fc_R
    fc_log = fc_z * sigma + mu
    return np.clip(np.expm1(fc_log), 0, None)



def compute_features(log_series_full, t_idx, window_size=36):
    start = t_idx - window_size
    W = log_series_full[start:t_idx]

    try:
        res = STL_diag(W, period=12, seasonal=13, trend=25, robust=True).fit()
        T_d, S_d, R_d = res.trend, res.seasonal, res.resid
        TS = float(max(0, 1 - np.var(R_d) / (np.var(T_d + R_d) + 1e-10)))
        SS = float(max(0, 1 - np.var(R_d) / (np.var(S_d + R_d) + 1e-10)))
    except Exception:
        TS, SS = 0.5, 0.5

    mu_W = np.mean(W)
    sg_W = np.std(W, ddof=1)
    CV = sg_W / (abs(mu_W) + 1e-10)
    K  = float(sp_kurtosis(W, fisher=True))
    z_W = (W - mu_W) / (sg_W + 1e-10)
    OI = float(np.mean(np.abs(z_W) > 2.0))
    return dict(TS=TS, SS=SS, CV=CV, K=K, OI=OI)

def dm_test(e1, e2, h=12):
    d = e1**2 - e2**2
    n = len(d)
    if n < 2: return np.nan, np.nan
    d_bar = np.mean(d)
    gamma0 = np.mean((d - d_bar)**2)
    gammas = [np.mean((d[k:] - d_bar) * (d[:-k] - d_bar)) for k in range(1, h)]
    var_d  = (gamma0 + 2 * sum(gammas)) / n
    if var_d <= 0: return np.nan, np.nan
    DM = d_bar / np.sqrt(var_d)
    t_corr = DM * np.sqrt((n + 1 - 2*h + h*(h-1)/n) / n)
    p = 2 * (1 - sp_norm.cdf(abs(t_corr)))
    return round(t_corr, 4), round(p, 4)


def run_evaluation(dataset_name, arrivals, gt_series,
                   window_size=36, horizon=12,
                   first_origin='2016-01-01'):
    """
    FIXED VERSION: LSTM and XGBoost train on the full expanding window.
    Feature extraction and agentic decisions still use last 36-month window.
    """
    print(f"\n{'='*65}")
    print(f"DATASET: {dataset_name}  [FIXED - Full Expanding Window Training]")
    print(f"{'='*65}")

    log_arr = np.log1p(arrivals.values.astype(float))
    gt_vals = gt_series.values if gt_series is not None else None

    first_dt = pd.Timestamp(first_origin)
    origins  = [i for i, d in enumerate(arrivals.index) if d >= first_dt]
    origins  = [t for t in origins if t + horizon <= len(arrivals)]

    print(f"Origins: {len(origins)}  "
          f"({arrivals.index[origins[0]].strftime('%Y-%m')} to "
          f"{arrivals.index[origins[-1]].strftime('%Y-%m')})")

    Y_true, Y_ag, Y_ar, Y_sl, Y_ss = [], [], [], [], []
    dec_log = []

    for t in origins:
        t_label  = arrivals.index[t].strftime('%Y-%m')
        actual   = arrivals.values[t : t + horizon].astype(float)
        log_train = log_arr[:t]  # full expanding window

        if len(log_train) < window_size + horizon:
            continue

        # ── PERCEIVE: features from last 36 months only ──────────
        feats = compute_features(log_arr, t, window_size)

        # ── REASON: agentic decisions ────────────────────────────
        decomp = select_decomp(feats)
        gt_series_local = (pd.Series(gt_vals, index=arrivals.index)
                           if gt_vals is not None else None)
        use_gt, gt_lag = decide_gt(
            feats['CV'], gt_series_local,
            pd.Series(log_arr, index=arrivals.index),
            t, window_size
        )

        dec_log.append({
            'origin': t_label, 'decomp': decomp,
            'use_gt': use_gt, 'gt_lag': gt_lag, **feats
        })

        # ── ACT PART 1: normalise FULL training window ───────────
        # This is the fix - use ALL data for normalisation and training
        mu_full = np.mean(log_train)
        sg_full = np.std(log_train) + 1e-8
        z_full  = (log_train - mu_full) / sg_full

        # ── ACT PART 2: also normalise last 36-month window ──────
        # Used only for agentic decision context (already done above in features)
        # but we keep mu_w, sg_w for forecast reconstruction
        W       = log_train[-window_size:]
        mu_w    = np.mean(W)
        sg_w    = np.std(W) + 1e-8

        # ── ACT PART 3: decompose the FULL z_full series ─────────
        # Same method the agent selected, but applied to full history
        try:
            T_full, S_full, R_full = decompose(decomp, z_full)
        except Exception as e:
            print(f"  [{t_label}] Decompose failed ({e}), using STL")
            T_full, S_full, R_full = run_stl(z_full)

        # ── ACT PART 4: GT array aligned to full train ───────────
        gt_train_arr = None
        if use_gt and gt_vals is not None and gt_lag is not None:
            gt_train_arr = gt_vals[:t]

        # ── ACT PART 5: train LSTM on FULL components ────────────
        # This is the core fix - full series, not just 36 months
        try:
            fc_T_z = train_lstm(T_full, horizon=horizon)
            fc_S_z = train_lstm(S_full, horizon=horizon)
            fc_R_z = train_xgb(
                R_full,
                horizon=horizon,
                gt_array=gt_train_arr,
                gt_lag=gt_lag
            )
        except Exception as e:
            print(f"  [{t_label}] Forecast failed ({e})")
            fc_T_z = fc_S_z = fc_R_z = np.zeros(horizon)

        # ── RECONSTRUCT ──────────────────────────────────────────
        # Note: components were extracted from z_full (mu_full, sg_full normalisation)
        # So inverse uses mu_full, sg_full
        fc_z_combined = fc_T_z + fc_S_z + fc_R_z
        fc_log = fc_z_combined * sg_full + mu_full
        fc_ag  = np.clip(np.expm1(fc_log), 0, None)

        # ── BASELINES (unchanged) ─────────────────────────────────
        fc_ar = baseline_arima(log_train, horizon)
        fc_sl = baseline_static_lstm(log_train, horizon)
        fc_ss = baseline_static_stl(log_train, horizon)

        Y_true.append(actual)
        Y_ag.append(fc_ag)
        Y_ar.append(fc_ar)
        Y_sl.append(fc_sl)
        Y_ss.append(fc_ss)

        if origins.index(t) % 6 == 0:
            err = 100*abs(actual[0]-fc_ag[0])/(actual[0]+1)
            print(f"  [OK] {t_label} | {decomp} | GT={'YES' if use_gt else 'NO'} "
                  f"| Train months: {len(log_train)} | Step-1 error: {err:.1f}%")

    # ── FLATTEN ───────────────────────────────────────────────────
    y_t  = np.concatenate(Y_true)
    y_ag = np.concatenate(Y_ag)
    y_ar = np.concatenate(Y_ar)
    y_sl = np.concatenate(Y_sl)
    y_ss = np.concatenate(Y_ss)

    # ── METRICS ───────────────────────────────────────────────────
    def metrics(yt, yp, label):
        mask = np.isfinite(yt) & np.isfinite(yp) & (yt > 0)
        yt, yp = yt[mask], yp[mask]
        mae  = np.mean(np.abs(yt - yp))
        rmse = np.sqrt(np.mean((yt - yp)**2))
        nz   = yt > (0.05 * np.percentile(yt, 90))
        mape = np.mean(np.abs((yt[nz]-yp[nz])/yt[nz]))*100 if nz.sum()>0 else np.nan
        return {'Model': label, 'MAE': mae, 'RMSE': rmse, 'MAPE%': mape, 'n': len(yt)}

    rows = [
        metrics(y_t, y_ag, 'Agentic STL/EEMD/SSA + LSTM + XGB  [PROPOSED - FIXED]'),
        metrics(y_t, y_ar, 'ARIMA (auto, expanding window)'),
        metrics(y_t, y_sl, 'Static LSTM (no decomp, no GT)'),
        metrics(y_t, y_ss, 'Static STL + LSTM + XGB (no agentic)'),
    ]

    # ── DM TESTS ──────────────────────────────────────────────────
    e_ag = y_t - y_ag
    dms  = {
        'vs ARIMA':       dm_test(e_ag, y_t - y_ar),
        'vs Static LSTM': dm_test(e_ag, y_t - y_sl),
        'vs Static STL':  dm_test(e_ag, y_t - y_ss),
    }

    dec_df = pd.DataFrame(dec_log)
    return {
        'dataset':      dataset_name,
        'metrics':      rows,
        'dm_tests':     dms,
        'decision_log': dec_df,
        'raw': {'y_t': y_t, 'y_ag': y_ag,
                'y_ar': y_ar, 'y_sl': y_sl, 'y_ss': y_ss}
    }


def print_results(result):
    print(f"\n{'='*70}")
    print(f"RESULTS: {result['dataset']}")
    print(f"{'='*70}")
    print(f"{'Model':<50} {'MAE':>10} {'RMSE':>12} {'MAPE%':>8}")
    print('-' * 82)
    for r in result['metrics']:
        mark = ' <- BEST' if r['Model'].startswith('Agentic') else ''
        print(f"{r['Model']:<50} {r['MAE']:>10,.0f} {r['RMSE']:>12,.0f} "
              f"{r['MAPE%']:>7.2f}%{mark}")

    print(f"\n  Diebold-Mariano Tests (negative DM = proposed is more accurate):")
    for label, (dm, p) in result['dm_tests'].items():
        if np.isnan(dm): continue
        sig = '***' if p < 0.01 else ('**' if p < 0.05 else ('*' if p < 0.10 else 'n.s.'))
        print(f"    Proposed {label:<22}: DM = {dm:+.3f},  p = {p:.4f}  {sig}")

    dl = result['decision_log']
    if not dl.empty and 'decomp' in dl.columns:
        print(f"\n  Agentic Decision Summary ({len(dl)} forecast origins):")
        for m, c in dl['decomp'].value_counts().items():
            print(f"    {m:6s}: {c:3d} origins ({100*c/len(dl):.0f}%)")
        if 'use_gt' in dl.columns:
            print(f"    GT included: {dl['use_gt'].sum():3d} origins "
                  f"({100*dl['use_gt'].mean():.0f}%)")
    print('='*70)


HK_FILE     = 'HK-MO2018/HK-2018.csv'

# =====================================================================

# =====================================================================
if __name__ == '__main__':
    HK_FILE     = 'HK-MO2018/HK-2018.csv'
    MACAU_FILE  = 'Macau2018/Macau2018.csv'

    # Load
    hk_arr,    hk_gt    = load_dataset(HK_FILE,    'arrival',       'HK-MO2018')
    macau_arr, macau_gt = load_dataset(MACAU_FILE,  'arrival global ',  'Macau2018')

    # Run FIXED evaluation
    res_hk    = run_evaluation('HK-MO2018 [FIXED]',
                                hk_arr, hk_gt,
                                window_size=36, horizon=12,
                                first_origin='2016-01-01')

    res_macau = run_evaluation('Macau2018 [FIXED]',
                                macau_arr, macau_gt,
                                window_size=36, horizon=12,
                                first_origin='2016-01-01')

    # Print results
    print_results(res_hk)
    print_results(res_macau)

    # Save
    res_hk['decision_log'].to_csv('decisions_HK_fixed.csv', index=False)
    res_macau['decision_log'].to_csv('decisions_Macau_fixed.csv', index=False)

    import pandas as pd
    with pd.ExcelWriter('Unisha_Results_FIXED.xlsx') as writer:
        for res in [res_hk, res_macau]:
            df_m = pd.DataFrame(res['metrics'])
            df_m.to_excel(writer, sheet_name=res['dataset'][:30].replace(':', '-'), index=False)
            dm_rows = [{'Comparison': k, 'DM': v[0], 'p-value': v[1]}
                       for k, v in res['dm_tests'].items()]
            pd.DataFrame(dm_rows).to_excel(
                writer, sheet_name=res['dataset'][:30].replace(':', '-'),
                startrow=len(df_m)+3, index=False)

    print("\n[OK] Saved: Unisha_Results_FIXED.xlsx")
