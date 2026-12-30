import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler


class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_csv(path):
    df = pd.read_csv(path)
    label_candidates = ['label', 'y', 'target', 'anomaly', 'class']
    label_col = None
    for c in label_candidates:
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        label_col = df.columns[-1]
    meta_cols = ['timestamp', 'time', 'id', 'index', 'date', 'datetime']
    feature_cols = [c for c in df.columns if c != label_col and c.lower() not in meta_cols]
    return df, feature_cols, label_col


def clip_outliers(df, feature_cols, lower_pct=1, upper_pct=99):
    if len(df) == 0:
        return df
    for col in feature_cols:
        if df[col].dropna().empty:
            continue
        low = np.percentile(df[col].dropna(), lower_pct)
        high = np.percentile(df[col].dropna(), upper_pct)
        df[col] = df[col].clip(low, high)
    return df


def preprocess_pipeline(df, feature_cols, cfg):
    if cfg.get('clip_outliers', True):
        df = clip_outliers(df, feature_cols, cfg.get('clip_lower_pct', 1), cfg.get('clip_upper_pct', 99))

    method = cfg.get('handle_nans', 'forward_fill')
    if method == 'forward_fill':
        df[feature_cols] = df[feature_cols].ffill().bfill()
    elif method == 'median':
        df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    elif method == 'mean':
        df[feature_cols] = df[feature_cols].fillna(df[feature_cols].mean())
    elif method == 'drop':
        df = df.dropna(subset=feature_cols)

    if cfg.get('difference_order', 0) > 0:
        for _ in range(cfg['difference_order']):
            df[feature_cols] = df[feature_cols].diff().bfill()

    if cfg.get('log_transform', False):
        for col in feature_cols:
            offset = 1e-6
            if df[col].min() >= 0:
                df[col] = np.log1p(df[col] + offset)
            else:
                shift = abs(df[col].min()) + offset
                df[col] = np.log1p(df[col] + shift)

    scaler_type = cfg.get('scaler', 'standard')
    if scaler_type == 'standard':
        scaler = StandardScaler()
    elif scaler_type == 'robust':
        scaler = RobustScaler()
    elif scaler_type == 'minmax':
        scaler = MinMaxScaler()
    else:
        scaler = None

    if scaler is not None:
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
    else:
        scaler = None

    return df, scaler


def apply_test_preprocessing(df, feature_cols, cfg, scaler):
    """Apply training preprocessing to test data using a pre-fitted scaler."""
    if cfg.get('clip_outliers', True):
        df = clip_outliers(df, feature_cols, cfg.get('clip_lower_pct', 1), cfg.get('clip_upper_pct', 99))

    method = cfg.get('handle_nans', 'forward_fill')
    if method == 'forward_fill':
        df[feature_cols] = df[feature_cols].ffill().bfill()
    elif method == 'median':
        df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    elif method == 'mean':
        df[feature_cols] = df[feature_cols].fillna(df[feature_cols].mean())
    elif method == 'drop':
        df = df.dropna(subset=feature_cols)

    if cfg.get('difference_order', 0) > 0:
        for _ in range(cfg['difference_order']):
            df[feature_cols] = df[feature_cols].diff().bfill()

    if cfg.get('log_transform', False):
        for col in feature_cols:
            offset = 1e-6
            if df[col].min() >= 0:
                df[col] = np.log1p(df[col] + offset)
            else:
                shift = abs(df[col].min()) + offset
                df[col] = np.log1p(df[col] + shift)

    if scaler is not None:
        df[feature_cols] = scaler.transform(df[feature_cols])

    return df


def _add_rolling(df, base_cols, windows):
    new = {}
    for col in base_cols:
        for w in windows:
            new[f'{col}_rmean_{w}'] = df[col].rolling(window=w, min_periods=1).mean()
            new[f'{col}_rstd_{w}'] = df[col].rolling(window=w, min_periods=1).std()
            new[f'{col}_rmin_{w}'] = df[col].rolling(window=w, min_periods=1).min()
            new[f'{col}_rmax_{w}'] = df[col].rolling(window=w, min_periods=1).max()
            new[f'{col}_rrange_{w}'] = new[f'{col}_rmax_{w}'] - new[f'{col}_rmin_{w}']
            new[f'{col}_rmedian_{w}'] = df[col].rolling(window=w, min_periods=1).median()
    return pd.concat([df, pd.DataFrame(new)], axis=1), list(new.keys())


def _add_ema(df, base_cols, spans):
    new = {}
    for col in base_cols:
        for span in spans:
            new[f'{col}_ema_{span}'] = df[col].ewm(span=span, min_periods=1, adjust=False).mean()
    return pd.concat([df, pd.DataFrame(new)], axis=1), list(new.keys())


def _add_diff(df, base_cols, diffs):
    new = {}
    for col in base_cols:
        for d in diffs:
            new[f'{col}_diff_{d}'] = df[col].diff(d)
            new[f'{col}_pct_{d}'] = df[col].pct_change(d)
    df = pd.concat([df, pd.DataFrame(new)], axis=1)
    all_cols = base_cols + list(new.keys())
    df[all_cols] = df[all_cols].bfill().fillna(0)
    return df, list(new.keys())


def _add_zscore(df, base_cols, windows):
    new = {}
    for col in base_cols:
        for w in windows:
            med = df[col].rolling(window=w, min_periods=1).median()
            mad = (df[col] - med).abs().rolling(window=w, min_periods=1).median()
            new[f'{col}_rzscore_{w}'] = (df[col] - med) / (mad + 1e-8)
    return pd.concat([df, pd.DataFrame(new)], axis=1), list(new.keys())


def _add_noise(df, base_cols, windows):
    new = {}
    for col in base_cols:
        for w in windows:
            rmean = df[col].rolling(window=w, min_periods=1).mean()
            rstd = df[col].rolling(window=w, min_periods=1).std()
            new[f'{col}_cv_{w}'] = rstd / (rmean.abs() + 1e-8)
    return pd.concat([df, pd.DataFrame(new)], axis=1), list(new.keys())


def _add_cross(df, base_cols, top_k):
    if len(base_cols) < 2:
        return df, []
    selected = df[base_cols].var().sort_values(ascending=False).head(top_k).index.tolist()
    new = {}
    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            a, b = selected[i], selected[j]
            new[f'interact_ratio_{a}_{b}'] = df[a] / (df[b] + 1e-8)
            new[f'interact_diff_{a}_{b}'] = df[a] - df[b]
    return pd.concat([df, pd.DataFrame(new)], axis=1), list(new.keys())


def engineer_features(df, feature_cols, cfg):
    if not cfg.get('add_features', False):
        return df, feature_cols
    p = cfg.get('feature_params', {})
    base = feature_cols[:]
    all_new = []

    df, new = _add_rolling(df, base, p.get('rolling_windows', [10]))
    all_new.extend(new)
    if p.get('use_ema', False):
        df, new = _add_ema(df, base, p.get('ema_spans', [5, 10, 20]))
        all_new.extend(new)
    if p.get('use_diff', False):
        df, new = _add_diff(df, base, p.get('diff_lags', [1]))
        all_new.extend(new)
    if p.get('use_zscore', False):
        df, new = _add_zscore(df, base, p.get('zscore_windows', [10, 20]))
        all_new.extend(new)
    if p.get('use_noise_features', False):
        df, new = _add_noise(df, base, p.get('noise_windows', [10, 20]))
        all_new.extend(new)
    if p.get('use_cross_features', False):
        df, new = _add_cross(df, base, p.get('cross_top_k', 5))
        all_new.extend(new)

    final = feature_cols + all_new
    df = df.replace([np.inf, -np.inf], np.nan)
    df[final] = df[final].ffill().bfill().fillna(0)
    return df, final


def create_windows(df, feature_cols, label_col, window_size, stride=1, window_norm=False):
    feats = df[feature_cols].values.astype(np.float32)
    labels = df[label_col].values.astype(np.float32) if label_col in df.columns else None
    n = (len(df) - window_size) // stride + 1
    X = np.zeros((n, window_size, len(feature_cols)), dtype=np.float32)
    y = np.zeros(n, dtype=np.float32) if labels is not None else None
    for i in range(n):
        s = i * stride
        e = s + window_size
        X[i] = feats[s:e]
        if labels is not None:
            y[i] = labels[e - 1]
    if window_norm:
        # Per-window z-score: zero-mean, unit-std within each window
        means = X.mean(axis=1, keepdims=True)
        stds = X.std(axis=1, keepdims=True)
        X = (X - means) / (stds + 1e-8)
    return X, y


def temporal_split(X, y, train_ratio):
    n = len(X)
    n_train = int(n * train_ratio)
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def get_dataloaders(config, df_train=None, feature_cols=None, label_col=None):
    if df_train is None:
        df_train, feature_cols, label_col = load_csv(config['train_file'])
    base_feature_cols = feature_cols[:]

    # split raw  data before preprocessing (fixes window overlap + scaler leak)
    n_raw = len(df_train)
    n_train_raw = int(n_raw * config['train_ratio'])
    df_tr_raw = df_train.iloc[:n_train_raw].copy()
    df_va_raw = df_train.iloc[n_train_raw:].copy()

    # fit preprocessing on training data only
    df_tr, scaler = preprocess_pipeline(df_tr_raw, feature_cols, config['preprocess'])

    # apply same preprocessing to validation using train-fitted scaler
    df_va = apply_test_preprocessing(df_va_raw, feature_cols, config['preprocess'], scaler)

    # feature engineering on both splits (using original base features)
    if config['preprocess'].get('add_features', False):
        df_tr, feature_cols = engineer_features(df_tr, base_feature_cols, config['preprocess'])
        df_va, _ = engineer_features(df_va, base_feature_cols, config['preprocess'])

    # create windows independently (no overlap between train/val)
    ws, stride = config['window_size'], config['stride']
    wn = config['preprocess'].get('window_norm', False)
    X_tr, y_tr = create_windows(df_tr, feature_cols, label_col, ws, stride, window_norm=wn)
    X_va, y_va = create_windows(df_va, feature_cols, label_col, ws, stride, window_norm=wn)

    print(f"[Supervised Data] Train: {len(y_tr)} (pos={int(y_tr.sum())} neg={len(y_tr)-int(y_tr.sum())}) | Val: {len(y_va)} (pos={int(y_va.sum())} neg={len(y_va)-int(y_va.sum())}) | Features: {len(feature_cols)} | Train anomaly rate: {y_tr.mean()*100:.4f}% | Val anomaly rate: {y_va.mean()*100:.2f}%")
    train_loader = DataLoader(TimeSeriesDataset(X_tr, y_tr), batch_size=config['training']['batch_size'], shuffle=True)
    val_loader = DataLoader(TimeSeriesDataset(X_va, y_va), batch_size=config['training']['batch_size'], shuffle=False)
    pos_weight = max(1.0, (1 - y_tr.mean()) / max(y_tr.mean(), 1e-6))
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'feature_cols': feature_cols,
        'base_feature_cols': base_feature_cols,
        'scaler': scaler,
        'input_dim': len(feature_cols),
        'pos_weight': pos_weight,
        'X_train': X_tr, 'y_train': y_tr,
        'X_val': X_va, 'y_val': y_va,
    }

# train/val/test if use autoencoder
def get_dataloaders_ae(config, df_train=None, feature_cols=None, label_col=None):
    if df_train is None:
        df_train, feature_cols, label_col = load_csv(config['train_file'])
    base_feature_cols = feature_cols[:]

    n_raw = len(df_train)
    train_end = int(n_raw * config.get('train_ratio', 0.85))
    val_end = int(n_raw * (config.get('train_ratio', 0.85) + config.get('val_ratio', 0.12)))
    val_end = min(val_end, n_raw)

    df_tr_raw = df_train.iloc[:train_end].copy()
    df_va_raw = df_train.iloc[train_end:val_end].copy()
    df_te_raw = df_train.iloc[val_end:].copy()

    # filter anomalies from train
    df_tr_normal = df_tr_raw[df_tr_raw[label_col] == 0].copy()
    print(f"[AE Data] Train raw: {len(df_tr_raw)} | Train normal: {len(df_tr_normal)} | Val: {len(df_va_raw)} | Test: {len(df_te_raw)}")

    # fit preprocessing on normal train data only
    df_tr, scaler = preprocess_pipeline(df_tr_normal, feature_cols, config['preprocess'])

    # apply same preprocessing to val and test
    df_va = apply_test_preprocessing(df_va_raw, feature_cols, config['preprocess'], scaler)
    df_te = apply_test_preprocessing(df_te_raw, feature_cols, config['preprocess'], scaler)

    # feature engineering
    if config['preprocess'].get('add_features', False):
        df_tr, feature_cols = engineer_features(df_tr, base_feature_cols, config['preprocess'])
        df_va, _ = engineer_features(df_va, base_feature_cols, config['preprocess'])
        df_te, _ = engineer_features(df_te, base_feature_cols, config['preprocess'])

    # create windows independently
    ws, stride = config['window_size'], config['stride']
    wn = config['preprocess'].get('window_norm', False)
    X_tr, _ = create_windows(df_tr, feature_cols, label_col, ws, stride, window_norm=wn)
    X_va, y_va = create_windows(df_va, feature_cols, label_col, ws, stride, window_norm=wn)
    X_te, y_te = create_windows(df_te, feature_cols, label_col, ws, stride, window_norm=wn)

    print(f"[AE Windows] Train: {len(X_tr)} | Val: {len(X_va)} (pos={int(y_va.sum())} neg={len(y_va)-int(y_va.sum())}) | Test: {len(X_te)} (pos={int(y_te.sum())} neg={len(y_te)-int(y_te.sum())})")

    # Autoencoder: target = input for train; labels preserved for val/test
    train_loader = DataLoader(TimeSeriesDataset(X_tr, X_tr), batch_size=config['training']['batch_size'], shuffle=True)
    val_loader = DataLoader(TimeSeriesDataset(X_va, y_va), batch_size=config['training']['batch_size'], shuffle=False)
    test_loader = None
    if len(X_te) > 0:
        test_loader = DataLoader(TimeSeriesDataset(X_te, y_te), batch_size=config['training']['batch_size'], shuffle=False)

    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'feature_cols': feature_cols,
        'base_feature_cols': base_feature_cols,
        'scaler': scaler,
        'input_dim': len(feature_cols),
    }


# flat window data for xgboost
def prepare_xgboost_data(config, df_train=None):
    if df_train is None:
        df_train, feature_cols, label_col = load_csv(config['train_file'])
    base_feature_cols = feature_cols[:]

    n_raw = len(df_train)
    n_train_raw = int(n_raw * config['train_ratio'])
    df_tr_raw = df_train.iloc[:n_train_raw].copy()
    df_va_raw = df_train.iloc[n_train_raw:].copy()

    df_tr, scaler = preprocess_pipeline(df_tr_raw, feature_cols, config['preprocess'])

    df_va = apply_test_preprocessing(df_va_raw, feature_cols, config['preprocess'], scaler)

    if config['preprocess'].get('add_features', False):
        df_tr, feature_cols = engineer_features(df_tr, base_feature_cols, config['preprocess'])
        df_va, _ = engineer_features(df_va, base_feature_cols, config['preprocess'])

    ws, stride = config['window_size'], config['stride']
    wn = config['preprocess'].get('window_norm', False)
    X_tr, y_tr = create_windows(df_tr, feature_cols, label_col, ws, stride, window_norm=wn)
    X_va, y_va = create_windows(df_va, feature_cols, label_col, ws, stride, window_norm=wn)

    # Flatten windows for XGBoost: (N, W, F) -> (N, W*F)
    X_tr_flat = X_tr.reshape(X_tr.shape[0], -1)
    X_va_flat = X_va.reshape(X_va.shape[0], -1)
    print(f"[XGB Data] Train: {len(y_tr)} windows (pos={int(y_tr.sum())} neg={len(y_tr)-int(y_tr.sum())}) | Val: {len(y_va)} windows (pos={int(y_va.sum())} neg={len(y_va)-int(y_va.sum())})")
    print(f"[XGB Data] train_ratio={config['train_ratio']} | Anomaly rate in train: {y_tr.mean()*100:.4f}% | Anomaly rate in val: {y_va.mean()*100:.2f}%")
    return {
        'X_train': X_tr_flat, 'y_train': y_tr,
        'X_val': X_va_flat, 'y_val': y_va,
        'feature_cols': feature_cols,
        'base_feature_cols': base_feature_cols,
        'scaler': scaler,
        'window_shape': (ws, len(feature_cols)),
    }


def run_eda(config):
    df, feature_cols, label_col = load_csv(config['train_file'])
    out_dir = config.get('results_dir', 'results')
    os.makedirs(out_dir, exist_ok=True)
    print("=" * 50)
    print("EDA REPORT")
    print("=" * 50)
    print(f"Shape: {df.shape}")
    print(f"Features: {len(feature_cols)}")
    print(f"Label column: {label_col}")
    print(f"\nClass distribution:\n{df[label_col].value_counts()}")
    print(f"Anomaly ratio: {df[label_col].mean():.4f}")
    missing = df[feature_cols].isnull().sum()
    if missing.sum() > 0:
        print(f"\nMissing values detected:\n{missing[missing > 0]}")
    else:
        print("\nNo missing values.")
    print("\nFeature stats:")
    print(df[feature_cols].describe())
    print(f"\nEDA complete. Plots saved to {out_dir}/")
