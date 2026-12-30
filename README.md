# Anomaly detection under sensor drift

Can a detector trained on one operating range recognize failures when the baseline shifts? This project compares gradient-boosted trees and a convolutional recurrent network on **137,192 observations from 33 sensors**. Only 570 timestamps (0.42%) were labeled anomalous.

[Read the final course report (PDF, 6 pages)](docs/course-report.pdf)

## What changed when the sensors drifted?

On the first test sequence, the correlation between train and test feature standard deviations was −0.83. After replacing each reading with its change from the previous timestep, that correlation rose to +0.88. This motivated a second set of experiments using first differences.

| Model | Training prefix | Raw validation AP | First-difference validation AP |
| --- | ---: | ---: | ---: |
| XGBoost | 95% | **0.9957** | 0.9922 |
| CNN–LSTM | 93% | 0.9235 | **0.9493** |

AP is average precision computed from validation scores using scikit-learn. Compare preprocessing choices within each row. The models used different chronological cutoffs because all positive labels occurred late in the sequence. The test sequences were unlabeled, so these experiments cannot establish a test improvement.

## Run the demo

Use Python 3.10–3.12 in a fresh virtual environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python run.py
```

The demo creates eight synthetic channels with short bursts of increased variance, trains both models with a reduced training budget, and merges their predictions. Inspect `submissions/demo_ensemble/task1_predictions.csv` and `task2_predictions.csv` for the binary outputs. The synthetic run checks the pipeline and will produce different scores from the original experiment.

## Use your own data

Place three chronological CSV files in a directory. The original course data is excluded.

| File | Columns |
| --- | --- |
| `train.csv` | Numeric sensor columns followed by binary label `y` |
| `test_simple.csv`, `test_complex.csv` | Same sensors in the same order, without labels |

Use enough rows for each split to contain complete 50-step windows and both classes. Adjust the split fractions in [run.py](run.py) for your event distribution.

```bash
python run.py --data data/local
```

This uses the full training settings in [config.yaml](config.yaml). Each run writes resolved configurations and logs under `results/`, model files under `checkpoints/`, and CSVs under `submissions/local_ensemble/`. Repeating a run with the same prefix replaces its models and predictions.

## How a timestamp gets flagged

1. [Preprocessing](preprocess.py) splits the timeline before fitting the scaler and constructing overlapping windows. Each window ends at the timestamp being classified.
2. [Training](train.py) flattens windows for XGBoost and preserves their temporal order for the [CNN–LSTM](models.py). The neural network combines two 1D convolutions, a two-layer LSTM and focal loss.
3. [Prediction](predict.py) selects an operating threshold from validation F1 for each model.
4. [The ensemble](ensemble.py) keeps XGBoost positives and adds CNN–LSTM positives belonging to runs of at least six timestamps. A three-point median filter removes isolated spikes and fills single-point gaps.

The run-length rule assumes anomalies persist. It can miss short events and uses neighboring predictions, so the final output is for offline analysis.
