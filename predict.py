import os
import sys
import yaml
import json
import torch
import numpy as np
import pandas as pd
import argparse
from datetime import datetime
from torch.utils.data import TensorDataset, DataLoader

from preprocess import load_csv, apply_test_preprocessing, engineer_features, create_windows
from models import build_model, apply_preset

class TeeLogger:
    """Tee stdout to both terminal and a log file"""
    def __init__(self, filepath, run_name=None):
        self.terminal = sys.stdout
        self.log = open(filepath, 'a', encoding='utf-8')
        header = f"\n{'='*60}\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"
        if run_name:
            header += f" Run: {run_name}"
        header += f"\n{'='*60}\n"
        self.log.write(header)
        self.log.flush()

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return self.terminal.isatty()

    def close(self):
        self.log.close()


def predict_pytorch(model, test_path, base_feature_cols, feature_cols, scaler,window_size, stride, device, preprocess_cfg):
    df_test, _, _ = load_csv(test_path)
    df_test = apply_test_preprocessing(df_test, base_feature_cols, preprocess_cfg, scaler)
    if preprocess_cfg.get('add_features', False):
        df_test, feature_cols = engineer_features(df_test, base_feature_cols, preprocess_cfg)
    original_len = len(df_test)
    feats = df_test[feature_cols].values.astype(np.float32)
    n = (len(df_test) - window_size) // stride + 1
    if n <= 0:
        raise ValueError(f"Test file too short ({original_len}) for window_size={window_size}")
    X = np.zeros((n, window_size, len(feature_cols)), dtype=np.float32)
    for i in range(n):
        s = i * stride
        X[i] = feats[s:s + window_size]
    loader = DataLoader(TensorDataset(torch.tensor(X)), batch_size=128, shuffle=False)
    probs = []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch[0].to(device))
            probs.extend(torch.sigmoid(logits).cpu().numpy().flatten())
    probs = np.array(probs)
    y_prob = np.zeros(original_len, dtype=float)
    for i, p in enumerate(probs):
        target_row = i * stride + window_size - 1
        if target_row < original_len:
            y_prob[target_row] = p
    if len(probs) > 0:
        y_prob[:window_size - 1] = probs[0]
    return y_prob


def predict_xgboost(model, test_path, base_feature_cols, feature_cols, scaler, window_size, stride, preprocess_cfg, window_shape, best_iteration=None):
    import xgboost as xgb
    df_test, _, _ = load_csv(test_path)
    df_test = apply_test_preprocessing(df_test, base_feature_cols, preprocess_cfg, scaler)
    if preprocess_cfg.get('add_features', False):
        df_test, feature_cols = engineer_features(df_test, base_feature_cols, preprocess_cfg)
    original_len = len(df_test)
    feats = df_test[feature_cols].values.astype(np.float32)
    n = (len(df_test) - window_size) // stride + 1
    if n <= 0:
        raise ValueError(f"Test file too short ({original_len}) for window_size={window_size}")
    X = np.zeros((n, window_size, len(feature_cols)), dtype=np.float32)
    for i in range(n):
        s = i * stride
        X[i] = feats[s:s + window_size]
    X_flat = X.reshape(X.shape[0], -1)
    dtest = xgb.DMatrix(X_flat)
    if best_iteration is not None and best_iteration >= 0:
        try:
            probs = model.predict(dtest, iteration_range=(0, best_iteration + 1))
            print(f"  [XGBoost] Predicted with best_iteration={best_iteration}")
        except TypeError:
            # Older XGBoost versions don't support iteration_range
            probs = model.predict(dtest, ntree_limit=best_iteration + 1)
            print(f"  [XGBoost] Predicted with ntree_limit={best_iteration + 1}")
    else:
        probs = model.predict(dtest)
        print(f"  [XGBoost] Predicted with full model (no best_iteration)")
    y_prob = np.zeros(original_len, dtype=float)
    for i, p in enumerate(probs):
        target_row = i * stride + window_size - 1
        if target_row < original_len:
            y_prob[target_row] = p
    if len(probs) > 0:
        y_prob[:window_size - 1] = probs[0]
    return y_prob


def main(config_path='config.yaml'):
    with open(config_path, 'r', encoding='utf-8') as f:
        current_config = yaml.safe_load(f)
    current_config = apply_preset(current_config)

    run_name = current_config.get('run_name') or current_config['model']['name']
    os.makedirs('results', exist_ok=True)
    log_path = f'results/{run_name}_predict.log'
    tee = TeeLogger(log_path, run_name=run_name)
    original_stdout = sys.stdout
    sys.stdout = tee

    try:
        _run_prediction(current_config)
    finally:
        sys.stdout = original_stdout
        tee.close()


def _run_prediction(current_config):
    is_xgboost = current_config['model']['name'] == 'XGBoost'
    model_name = current_config['model']['name']
    run_name = current_config.get('run_name')
    folder = run_name if run_name else model_name
    ckpt_dir = os.path.join(current_config['checkpoint_dir'], folder)
    sub_dir = os.path.join(current_config['submission_dir'], folder)
    os.makedirs(sub_dir, exist_ok=True)

    if is_xgboost:
        import xgboost as xgb
        model_path = os.path.join(ckpt_dir, 'best_model.json')
        # Fallback: if run_name folder doesn't exist, try model_name folder
        if not os.path.exists(model_path):
            fallback_dir = os.path.join(current_config['checkpoint_dir'], model_name)
            fallback_path = os.path.join(fallback_dir, 'best_model.json')
            if os.path.exists(fallback_path):
                print(f"[Predict] Warning: model not in {ckpt_dir}, using fallback {fallback_dir}")
                ckpt_dir = fallback_dir
                model_path = fallback_path
            else:
                raise FileNotFoundError(f"XGBoost model not found in {ckpt_dir} or {fallback_dir}")
        print(f"[Predict] Loading XGBoost model from {model_path}")
        model = xgb.Booster()
        model.load_model(model_path)
        meta_path = os.path.join(ckpt_dir, 'best_model_meta.json')
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        model_config = meta['config']
        window_shape = meta['window_shape']
        best_iteration = meta.get('best_iteration')
        print(f"[Predict] XGBoost best_iteration={best_iteration}")
    else:
        ckpt_path = os.path.join(ckpt_dir, 'best_model.pt')
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"PyTorch checkpoint not found: {ckpt_path}")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model_config = ckpt.get('config', current_config)
        model = build_model(model_config, ckpt['input_dim']).to(device)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        window_shape = None

    # Reconstruct preprocessing using model config
    from preprocess import get_dataloaders, prepare_xgboost_data
    if is_xgboost:
        data = prepare_xgboost_data(model_config)
    else:
        data = get_dataloaders(model_config)
    feature_cols = data['feature_cols']
    base_feature_cols = data['base_feature_cols']
    scaler = data['scaler']

    # Determine threshold from validation (use current_config so you can experiment
    # with threshold methods without retraining)
    if is_xgboost:
        from preprocess import prepare_xgboost_data
        d = prepare_xgboost_data(model_config)
        import xgboost as xgb
        dval = xgb.DMatrix(d['X_val'])
        if best_iteration is not None and best_iteration >= 0:
            try:
                val_prob = model.predict(dval, iteration_range=(0, best_iteration + 1))
            except TypeError:
                val_prob = model.predict(dval, ntree_limit=best_iteration + 1)
        else:
            val_prob = model.predict(dval)
        from models import evaluate_numpy
        val_metrics = evaluate_numpy(d['y_val'], val_prob, current_config)
    else:
        from models import evaluate_model
        val_metrics = evaluate_model(model, data['val_loader'], device, current_config)
    threshold = val_metrics['threshold']
    print(f"[Predict] Threshold method: {current_config['evaluation']['threshold_method']} | Threshold: {threshold:.4f}")

    test_files = [('task1', current_config['test_simple_file']),
                  ('task2', current_config['test_complex_file'])]
    for task_name, test_file in test_files:
        print(f"[Predict] {task_name}: {test_file}")
        if is_xgboost:
            prob = predict_xgboost(
                model, test_file, base_feature_cols, feature_cols, scaler,
                model_config['window_size'], model_config['stride'],
                model_config['preprocess'], window_shape, best_iteration
            )
        else:
            prob = predict_pytorch(
                model, test_file, base_feature_cols, feature_cols, scaler,
                model_config['window_size'], model_config['stride'], device,
                model_config['preprocess']
            )
        pred = (prob >= threshold).astype(int)
        out_path = os.path.join(sub_dir, f'{task_name}_predictions.csv')
        pd.DataFrame({'y_pred': pred}).to_csv(out_path, index=False)
        # Also save raw probabilities for ensembling
        prob_path = os.path.join(sub_dir, f'{task_name}_probabilities.csv')
        pd.DataFrame({'y_prob': prob}).to_csv(prob_path, index=False)
        print(f"  -> SAVED CSV: {out_path} | Anomalies: {pred.sum()} ({100 * pred.mean():.2f}%)")
    print(f"[Predict] All submissions saved to: {sub_dir}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate predictions from trained model')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config YAML file (default: config.yaml)')
    args = parser.parse_args()
    main(config_path=args.config)
