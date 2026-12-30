"""
ensemble.py
Ensemble strategies for combining model predictions.

Weighted mode (default):
    python ensemble.py \
        --mode weighted \
        --model XGBoost_diff1 --score 0.9922 \
        --model CNN_LSTM_diff1 --score 0.9493 \
        --threshold 0.5 \
        --name ensemble_weighted

Patch mode (task-specific patch structure ensemble):
    python ensemble.py \
        --mode patch \
        --model XGBoost_diff1 \
        --model CNN_LSTM_diff1 \
        --min-patch 6 \
        --name ensemble_patch
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
from scipy.ndimage import label as scipy_label
from scipy.signal import medfilt


# ------------------------------------------------------------------
# Patch analysis helpers
# ------------------------------------------------------------------
def get_patch_lengths(arr):
    """Returns array where each anomaly point has its patch length."""
    result = np.zeros_like(arr)
    labeled, n = scipy_label(arr)
    for i in range(1, n + 1):
        mask = labeled == i
        result[mask] = mask.sum()
    return result


def analyze_patches(name, arr):
    """Print patch statistics for debugging."""
    labeled, n = scipy_label(arr)
    if n == 0:
        print(f"  {name}: 0 patches")
        return
    lengths = [np.sum(labeled == i) for i in range(1, n + 1)]
    lengths = np.array(lengths)
    isolated = np.sum(lengths == 1)
    short = np.sum((lengths >= 2) & (lengths < 5))
    medium = np.sum((lengths >= 5) & (lengths <= 20))
    long_p = np.sum(lengths > 20)
    median_len = np.median(lengths)
    print(f"  {name}: {n} patches | isolated={isolated} | short={short} | medium={medium} | long={long_p} | median={median_len:.1f}")


def smart_ensemble_task1(xgb_pred, lstm_pred, min_patch=6):
    """Task 1: XGB base + LSTM only if patch >= min_patch."""
    final = np.zeros_like(xgb_pred)
    final[xgb_pred == 1] = 1
    lstm_lengths = get_patch_lengths(lstm_pred)
    final[(lstm_pred == 1) & (lstm_lengths >= min_patch) & (final == 0)] = 1
    return final


def smart_ensemble_task2(xgb_pred, lstm_pred, min_patch=6):
    """Task 2: Both agree + XGB-only + LSTM-only if patch >= min_patch."""
    final = np.zeros_like(xgb_pred)
    final[(xgb_pred == 1) & (lstm_pred == 1)] = 1
    final[(xgb_pred == 1) & (lstm_pred == 0)] = 1
    lstm_lengths = get_patch_lengths(lstm_pred)
    final[(lstm_pred == 1) & (xgb_pred == 0) & (lstm_lengths >= min_patch)] = 1
    return final


# ------------------------------------------------------------------
# Weighted ensemble
# ------------------------------------------------------------------
def ensemble_weighted(models, scores, threshold=0.5, task='task1', submission_dir='submissions'):
    scores = np.array(scores, dtype=float)
    weights = scores / scores.sum()
    print(f"[Ensemble] Task: {task}")
    print(f"[Ensemble] Models: {models}")
    print(f"[Ensemble] Weights: {weights}")
    print(f"[Ensemble] Threshold: {threshold}")

    probs_list = []
    for model_name, weight in zip(models, weights):
        prob_path = os.path.join(submission_dir, model_name, f'{task}_probabilities.csv')
        if not os.path.exists(prob_path):
            print(f"[Ensemble] ERROR: {prob_path} not found. Run predict.py for {model_name} first.")
            sys.exit(1)
        df = pd.read_csv(prob_path)
        probs_list.append(df['y_prob'].values * weight)
        print(f"  {model_name}: loaded {len(df)} rows")

    ensemble_prob = np.sum(probs_list, axis=0)
    ensemble_pred = (ensemble_prob >= threshold).astype(int)
    print(f"[Ensemble] Weighted prob range: [{ensemble_prob.min():.4f}, {ensemble_prob.max():.4f}]")
    print(f"[Ensemble] Predicted anomalies: {ensemble_pred.sum()} ({ensemble_pred.mean()*100:.2f}%)")
    return ensemble_pred, ensemble_prob


# ------------------------------------------------------------------
# Patch ensemble
# ------------------------------------------------------------------
def ensemble_patch(models, min_patch=6, task='task1', submission_dir='submissions'):
    if len(models) != 2:
        print("[Ensemble] ERROR: patch mode requires exactly 2 --model args (XGB first, LSTM second)")
        sys.exit(1)

    xgb_name, lstm_name = models[0], models[1]
    print(f"[Ensemble] Task: {task}")
    print(f"[Ensemble] XGB:  {xgb_name}")
    print(f"[Ensemble] LSTM: {lstm_name}")
    print(f"[Ensemble] Min patch: {min_patch}")

    # Load binary predictions (not probabilities)
    xgb_path = os.path.join(submission_dir, xgb_name, f'{task}_predictions.csv')
    lstm_path = os.path.join(submission_dir, lstm_name, f'{task}_predictions.csv')

    for p, label in [(xgb_path, 'XGB'), (lstm_path, 'LSTM')]:
        if not os.path.exists(p):
            print(f"[Ensemble] ERROR: {p} not found. Run predict.py for {label} first.")
            sys.exit(1)

    xgb_pred = pd.read_csv(xgb_path)['y_pred'].values.astype(int)
    lstm_pred = pd.read_csv(lstm_path)['y_pred'].values.astype(int)

    print(f"\n  Input patch analysis:")
    analyze_patches(f"XGBoost ({xgb_name})", xgb_pred)
    analyze_patches(f"LSTM    ({lstm_name})", lstm_pred)

    both = (xgb_pred == 1) & (lstm_pred == 1)
    print(f"\n  Both agree: {both.sum()} points")

    if task == 'task1':
        final = smart_ensemble_task1(xgb_pred, lstm_pred, min_patch)
        print(f"\n  Strategy: XGB base + LSTM patches >= {min_patch}")
    else:
        final = smart_ensemble_task2(xgb_pred, lstm_pred, min_patch)
        print(f"\n  Strategy: Both agree + XGB-only + LSTM patches >= {min_patch}")

    xgb_only = (xgb_pred == 1) & (lstm_pred == 0)
    lstm_only = (lstm_pred == 1) & (xgb_pred == 0)
    final_lstm_only = (final == 1) & (xgb_pred == 0)
    print(f"\n  XGB-only kept:     {xgb_only.sum()}")
    print(f"  LSTM-only input:   {lstm_only.sum()}")
    print(f"  LSTM-only kept:    {final_lstm_only.sum()}")
    print(f"  Final anomalies:   {final.sum()} ({final.mean()*100:.2f}%)")

    return final, None


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Ensemble multiple model predictions')
    parser.add_argument('--mode', choices=['weighted', 'patch'], default='weighted',
                        help='Ensemble strategy (default: weighted)')
    parser.add_argument('--model', action='append', required=True,
                        help='Model folder name in submissions/ (for patch: first=XGB, second=LSTM)')
    parser.add_argument('--score', action='append', type=float,
                        help='Validation AUC-PR score (required for weighted mode)')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Threshold on weighted probability (weighted mode only)')
    parser.add_argument('--min-patch', type=int, default=6,
                        help='Minimum patch length for LSTM-only predictions to survive (patch mode only)')
    parser.add_argument('--medfilt', type=int, default=0, metavar='K',
                        help='Apply median filter with kernel size K (odd number, e.g. 3 or 5) as final post-processing')
    parser.add_argument('--name', type=str, default='ensemble', help='Output folder name')
    parser.add_argument('--submission-dir', type=str, default='submissions')
    args = parser.parse_args()

    if args.mode == 'weighted':
        if args.score is None or len(args.model) != len(args.score):
            print("[Ensemble] ERROR: weighted mode requires --score for each --model")
            sys.exit(1)
        ensemble_fn = lambda task: ensemble_weighted(
            args.model, args.score, args.threshold, task, args.submission_dir
        )
    else:
        ensemble_fn = lambda task: ensemble_patch(
            args.model, args.min_patch, task, args.submission_dir
        )

    out_dir = os.path.join(args.submission_dir, args.name)
    os.makedirs(out_dir, exist_ok=True)

    for task in ['task1', 'task2']:
        print(f"\n{'='*60}")
        print(f"[Ensemble] {task.upper()} — {args.mode} mode")
        print(f"{'='*60}")
        pred, prob = ensemble_fn(task)

        # Optional median filter post-processing
        if args.medfilt > 0:
            if args.medfilt % 2 == 0:
                print(f"[Ensemble] WARNING: medfilt kernel {args.medfilt} is even; using {args.medfilt+1}")
                args.medfilt += 1
            print(f"[Ensemble] Applying medfilt (kernel={args.medfilt})...")
            before = pred.sum()
            pred = medfilt(pred, kernel_size=args.medfilt)
            pred = (pred >= 0.5).astype(int)
            after = pred.sum()
            print(f"[Ensemble] Anomalies before: {before} | after: {after} (delta: {after-before:+d})")

        pred_path = os.path.join(out_dir, f'{task}_predictions.csv')
        pd.DataFrame({'y_pred': pred}).to_csv(pred_path, index=False)
        print(f"  -> Saved {pred_path}")

        if prob is not None:
            prob_path = os.path.join(out_dir, f'{task}_probabilities.csv')
            pd.DataFrame({'y_prob': prob}).to_csv(prob_path, index=False)
            print(f"  -> Saved {prob_path}")

    print(f"\n{'='*60}")
    print(f"[Ensemble] All outputs saved to: {out_dir}/")


if __name__ == '__main__':
    main()
