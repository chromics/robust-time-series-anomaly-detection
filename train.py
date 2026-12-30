import os
import sys
import yaml
import copy
import json
import torch
import numpy as np
import argparse
from datetime import datetime
from preprocess import get_dataloaders, prepare_xgboost_data
from models import build_model, build_loss, build_scheduler, evaluate_model, evaluate_numpy, apply_preset

# stdout to both terminal n log files
class TeeLogger:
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


def train_epoch(model, loader, criterion, optimizer, device, grad_clip, noise_std=0.0):
    model.train()
    total_loss = 0.0
    for X, y in loader:
        X, y = X.to(device), y.to(device).unsqueeze(1)
        if noise_std > 0:
            X = X + torch.randn_like(X) * noise_std
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def train_pytorch(config):
    seed = config['training']['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print(f"[Train] Device: {device}")
    print(f"[Supervised Config] train_ratio={config.get('train_ratio', 0.92)} | model={config['model']['name']}")

    data = get_dataloaders(config)
    train_loader = data['train_loader']
    val_loader = data['val_loader']
    input_dim = data['input_dim']
    pos_weight = data['pos_weight']

    model = build_model(config, input_dim).to(device)
    criterion = build_loss(config, pos_weight).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['lr'],
                                 weight_decay=config['training']['weight_decay'])
    scheduler = build_scheduler(optimizer, config)

    best_aucpr = 0.0
    best_epoch = 0
    patience = config['training']['early_stop_patience']
    model_name = config['model']['name']
    run_name = config.get('run_name')
    folder = run_name if run_name else model_name
    ckpt_dir = os.path.join(config['checkpoint_dir'], folder)
    os.makedirs(ckpt_dir, exist_ok=True)
    history = []

    for epoch in range(1, config['training']['epochs'] + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device,
                                  config['training']['grad_clip_norm'],
                                  config['training'].get('noise_std', 0.0))
        val_metrics = evaluate_model(model, val_loader, device, config)
        aucpr = val_metrics['auc_pr']

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(aucpr)
            else:
                scheduler.step()

        history.append({'epoch': epoch, 'loss': train_loss, **val_metrics})
        print(f"Epoch {epoch:03d} | Loss: {train_loss:.4f} | AUC-PR: {aucpr:.4f} | "
              f"F1: {val_metrics['f1']:.4f} | P: {val_metrics['precision']:.4f} | R: {val_metrics['recall']:.4f}")

        if aucpr > best_aucpr:
            best_aucpr = aucpr
            best_epoch = epoch
            ckpt = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_aucpr': aucpr,
                'config': config,
                'input_dim': input_dim,
                'history': history,
            }
            torch.save(ckpt, os.path.join(ckpt_dir, 'best_model.pt'))
            print(f"  -> New best model saved (AUC-PR: {aucpr:.4f})")

        if epoch - best_epoch >= patience:
            print(f"[Train] Early stopping at epoch {epoch} (best: {best_epoch})")
            break

    print(f"[Train] Best Val AUC-PR: {best_aucpr:.4f} at epoch {best_epoch}")
    return best_aucpr


def train_xgboost(config):
    import xgboost as xgb
    print("[Train] XGBoost training")
    data = prepare_xgboost_data(config)
    print(f"[XGB Data] Train: {len(data['y_train'])} windows | Pos: {data['y_train'].sum():.0f} | Neg: {len(data['y_train']) - data['y_train'].sum():.0f}")
    print(f"[XGB Data] Val:   {len(data['y_val'])} windows   | Pos: {data['y_val'].sum():.0f} | Neg: {len(data['y_val']) - data['y_val'].sum():.0f}")
    dtrain = xgb.DMatrix(data['X_train'], label=data['y_train'])
    dval = xgb.DMatrix(data['X_val'], label=data['y_val'])

    params = dict(config.get('xgboost', {}))  # shallow copy to avoid mutating config
    train_params = {
        'num_boost_round': params.pop('num_boost_round', 500),
        'early_stopping_rounds': params.pop('early_stopping_rounds', 20),
        'verbose_eval': params.pop('verbose_eval', 20),
    }
    params.setdefault('objective', 'binary:logistic')
    params.setdefault('eval_metric', 'aucpr')
    params.setdefault('scale_pos_weight', float((1 - data['y_train'].mean()) / max(data['y_train'].mean(), 1e-6)))
    params.setdefault('max_depth', 6)
    params.setdefault('learning_rate', 0.1)
    params.setdefault('subsample', 0.8)
    params.setdefault('colsample_bytree', 0.8)
    params.setdefault('seed', config['training']['seed'])

    evals = [(dtrain, 'train'), (dval, 'val')]
    model = xgb.train(params, dtrain, evals=evals, **train_params)

    # Use best iteration if early stopping found one
    best_iter = getattr(model, 'best_iteration', None)
    if best_iter is not None and best_iter >= 0:
        print(f"[XGBoost] Best iteration: {best_iter}")
        val_prob = model.predict(dval, iteration_range=(0, best_iter + 1))
        print(f"[XGBoost] Evaluated with best iteration ({best_iter}) — NOT full model")
    else:
        print(f"[XGBoost] Warning: best_iteration not found — using full model (may be overfitted)")
        val_prob = model.predict(dval)
    metrics = evaluate_numpy(data['y_val'], val_prob, config)
    print(f"[Train] Val AUC-PR: {metrics['auc_pr']:.4f} | F1: {metrics['f1']:.4f}")

    run_name = config.get('run_name') or config['model']['name']
    ckpt_dir = os.path.join(config['checkpoint_dir'], run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    model.save_model(os.path.join(ckpt_dir, 'best_model.json'))
    # Also save config and metadata
    meta = {
        'config': config,
        'metrics': {k: float(v) if hasattr(v, 'item') else v for k, v in metrics.items()},
        'window_shape': data['window_shape'],
        'best_iteration': int(best_iter) if best_iter is not None else None,
    }
    with open(os.path.join(ckpt_dir, 'best_model_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    return metrics['auc_pr']


def main(config_path='config.yaml'):
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    config = apply_preset(config)

    run_name = config.get('run_name') or config['model']['name']
    os.makedirs('results', exist_ok=True)
    log_path = f'results/{run_name}_train.log'
    tee = TeeLogger(log_path, run_name=run_name)
    original_stdout = sys.stdout
    sys.stdout = tee

    try:
        if config.get('run_ablation', False):
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            run_ablation(config, device)
        elif config['model']['name'] == 'XGBoost':
            train_xgboost(config)
        else:
            train_pytorch(config)
    finally:
        sys.stdout = original_stdout
        tee.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train anomaly detection model')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config YAML file (default: config.yaml)')
    args = parser.parse_args()
    main(config_path=args.config)
