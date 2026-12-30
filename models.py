import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, confusion_matrix, precision_recall_curve, roc_auc_score


def deep_merge(base, override):
    """Recursively merge override dict into base dict"""
    result = copy.deepcopy(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def apply_preset(config):
    """Apply model-specific preset + preprocessing preset to config"""
    name = config['model']['name']
    model_presets = config.get('model_presets', {})
    if name in model_presets:
        config = deep_merge(config, model_presets[name])
        config['model']['name'] = name

    pp_name = config.get('preprocess_preset', 'raw')
    pp_presets = config.get('preprocess_presets', {})
    if pp_name in pp_presets:
        config = deep_merge(config, pp_presets[pp_name])
    return config


# ---------- Models ----------
class CNN_LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.3, cnn_channels=[64, 128], kernel_size=3):
        super().__init__()
        layers = []
        in_ch = input_dim
        for out_ch in cnn_channels:
            layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_ch), nn.ReLU(), nn.Dropout(dropout / 2)
            ])
            in_ch = out_ch
        self.cnn = nn.Sequential(*layers)
        self.lstm = nn.LSTM(
            in_ch, hidden_dim, num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Dropout(dropout / 2), nn.Linear(hidden_dim // 2, 1)
        )
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x)
        return self.classifier(h_n[-1])

def build_model(config, input_dim):
    name = config['model']['name']
    kwargs = {'input_dim': input_dim, 'hidden_dim': config['model']['hidden_dim'], 'num_layers': config['model']['num_layers'], 'dropout': config['model']['dropout']}
    if name in ('CNN_LSTM', 'CNN_LSTM_raw'):
        kwargs['cnn_channels'] = config['model'].get('cnn_channels', [64, 128])
        kwargs['kernel_size'] = config['model'].get('kernel_size', 3)
        kwargs.pop('bidirectional', None)
        model = CNN_LSTM(**kwargs)
    else:
        raise ValueError(f"Unknown model: {name}")
    print(f"[Model] {name} | {sum(p.numel() for p in model.parameters()):,} parameters")
    return model


# ---------- Losses ----------
class WeightedBCE(nn.Module):
    def __init__(self, pos_weight=1.0):
        super().__init__()
        self.register_buffer('pos_weight', torch.tensor([float(pos_weight)]))
    def forward(self, logits, targets):
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1.0 - p_t) ** self.gamma * bce).mean()

class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        xs_pos = probs
        xs_neg = 1 - probs
        if self.clip and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)
        los_pos = targets * torch.log(xs_pos.clamp(min=1e-8))
        los_neg = (1 - targets) * torch.log(xs_neg.clamp(min=1e-8))
        loss = los_pos + los_neg
        loss = torch.where(targets == 1, loss * (1 - xs_pos) ** self.gamma_pos,
                           loss * xs_neg ** self.gamma_neg)
        return -loss.mean()

def build_loss(config, pos_weight=1.0):
    name = config['training']['loss']
    if name == 'WeightedBCE':
        pw = config['training'].get('pos_weight') or pos_weight
        return WeightedBCE(pos_weight=pw)
    elif name == 'FocalLoss':
        return FocalLoss(gamma=config['training'].get('focal_gamma', 2.0))
    elif name == 'AsymmetricLoss':
        return AsymmetricLoss()
    else:
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(pos_weight)]))


# ---------- Scheduler ----------
def build_scheduler(optimizer, config):
    name = config['training'].get('scheduler', 'plateau')
    if name == 'plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    elif name == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['training']['epochs'])
    elif name == 'step':
        return optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    return None


# ---------- Evaluation ----------
def fbeta_score(y_true, y_pred, beta=1.0):
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    if p + r == 0:
        return 0.0
    return (1 + beta**2) * (p * r) / (beta**2 * p + r)

def select_threshold(y_true, y_prob, config=None):
    method = config['evaluation']['threshold_method'] if config else 'f1'
    if method == 'f1':
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
        f1s = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        best_idx = np.argmax(f1s)
        # precision_recall_curve: f1s[0] has no threshold (predict nothing)
        # f1s[i] for i>=1 maps to thresholds[i-1]
        if best_idx == 0:
            return float(np.max(y_prob)) + 1e-5
        return float(thresholds[best_idx - 1])
    elif method == 'pr_auc':
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
        scores = precisions + recalls
        best_idx = np.argmax(scores)
        if best_idx == 0:
            return float(np.max(y_prob)) + 1e-5
        return float(thresholds[best_idx - 1])
    elif method == 'youden':
        from sklearn.metrics import roc_curve
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        youden = tpr - fpr
        best_idx = np.argmax(youden)
        return float(thresholds[best_idx])
    elif method == 'precision_target':
        target = config['evaluation']['precision_target']
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
        valid = np.where(precisions >= target)[0]
        if len(valid) == 0:
            return 0.5
        best_idx = valid[-1]
        if best_idx == 0:
            return float(np.max(y_prob)) + 1e-5
        return float(thresholds[best_idx - 1])
    elif method == 'rate_match':
        # Set threshold so predicted positive rate matches training anomaly rate
        target_rate = config['evaluation'].get('target_anomaly_rate', 0.0042)
        return float(np.percentile(y_prob, 100 * (1 - target_rate)))
    return 0.5


def evaluate_model(model, loader, device, config=None):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            logits = model(X)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            all_probs.extend(probs)
            all_labels.extend(y.numpy().flatten())
    probs = np.array(all_probs)
    labels = np.array(all_labels)

    if len(np.unique(labels)) <= 1:
        return {'auc_pr': 0.0, 'auc_roc': 0.0, 'f1': 0.0, 'fbeta': 0.0,
                'precision': 0.0, 'recall': 0.0, 'threshold': 0.5,
                'confusion_matrix': np.zeros((2,2)), 'all_probs': probs, 'all_labels': labels}

    auc_pr = average_precision_score(labels, probs)
    try:
        auc_roc = roc_auc_score(labels, probs)
    except ValueError:
        auc_roc = 0.0
    threshold = select_threshold(labels, probs, config)
    preds = (probs >= threshold).astype(int)
    beta = config['evaluation']['beta_f1'] if config else 1.0
    return {
        'auc_pr': auc_pr, 'auc_roc': auc_roc,
        'f1': f1_score(labels, preds, zero_division=0),
        'fbeta': fbeta_score(labels, preds, beta),
        'precision': precision_score(labels, preds, zero_division=0),
        'recall': recall_score(labels, preds, zero_division=0),
        'threshold': threshold,
        'confusion_matrix': confusion_matrix(labels, preds),
        'all_probs': probs, 'all_labels': labels,
    }


def evaluate_numpy(y_true, y_prob, config=None):
    """Evaluate for XGBoost / numpy arrays."""
    if len(np.unique(y_true)) <= 1:
        return {'auc_pr': 0.0, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 'threshold': 0.5}
    auc_pr = average_precision_score(y_true, y_prob)
    threshold = select_threshold(y_true, y_prob, config)
    preds = (y_prob >= threshold).astype(int)
    return {
        'auc_pr': auc_pr,
        'f1': f1_score(y_true, preds, zero_division=0),
        'fbeta': fbeta_score(y_true, preds, config['evaluation']['beta_f1'] if config else 1.0),
        'precision': precision_score(y_true, preds, zero_division=0),
        'recall': recall_score(y_true, preds, zero_division=0),
        'threshold': threshold,
    }
