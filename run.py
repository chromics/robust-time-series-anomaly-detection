"""Run both detectors and the patch ensemble on synthetic or local CSVs."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

import train
import predict


def synthetic_data(folder):
    rng = np.random.default_rng(42)
    folder.mkdir(parents=True, exist_ok=True)
    for name, size in [("train", 4000), ("test_simple", 600), ("test_complex", 800)]:
        x = rng.normal(0, 0.25, size=(size, 8))
        y = np.zeros(size, dtype=int)
        for start in range(70, size - 16, 110):
            y[start:start + 16] = 1
            x[start:start + 16, :4] += rng.normal(0, 2, (16, 4))
        df = pd.DataFrame(x, columns=[f"f{i+1}" for i in range(8)])
        if name == "train":
            df["y"] = y
        df.to_csv(folder / f"{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Folder with train and both test CSVs")
    args = parser.parse_args()
    folder = args.data or Path("data/synthetic")
    if args.data is None:
        synthetic_data(folder)
    prefix = "local" if args.data else "demo"
    Path("results").mkdir(exist_ok=True)
    names = []
    for model, ratio in [("XGBoost", 0.95), ("CNN_LSTM", 0.93)]:
        cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf8"))
        cfg["model"]["name"] = model
        cfg["train_ratio"] = ratio
        cfg["run_name"] = f"{prefix}_{model}"
        names.append(cfg["run_name"])
        for key in ["train", "test_simple", "test_complex"]:
            cfg[key + "_file"] = str(folder / f"{key}.csv")
        if not args.data:
            cfg["model_presets"]["CNN_LSTM"]["training"]["epochs"] = 3
            cfg["model_presets"]["XGBoost"]["xgboost"]["num_boost_round"] = 20
        path = Path("results") / (cfg["run_name"] + ".yaml")
        path.write_text(yaml.safe_dump(cfg), encoding="utf8")
        train.main(str(path))
        predict.main(str(path))
    subprocess.run([sys.executable, "ensemble.py", "--mode", "patch",
                    "--model", names[0], "--model", names[1], "--min-patch", "6",
                    "--medfilt", "3", "--name", prefix + "_ensemble"], check=True)


if __name__ == "__main__":
    main()
