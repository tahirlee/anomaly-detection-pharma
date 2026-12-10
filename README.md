# Anomaly Detection

Training and evaluation code for anomaly detection and image classification on tablet images.

## Install

```bash
conda create -n pvad python=3.11 -y
conda activate pvad
pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

## Data

Images are not included. Expected layout:

```
dataset/pv_ad/train/normal/
dataset/pv_ad/validation/normal/
dataset/pv_ad/validation/defective/
dataset/pv_ad/test1/normal/
dataset/pv_ad/test1/defective/
dataset/pv_ad/test1_alldefects/defective/   (+ labels.csv)
dataset/pillQC/test/normal/
dataset/pillQC/test/defective/
```

Paths and settings are in `config.py`.

## Run

Windows: `run_all.bat`. Or step by step:

```bash
python check_data.py
python make_splits.py
python run_classifiers.py --seeds 7
python run_autoencoder.py
python run_ad.py --full-only --seeds 0
python run_classifiers.py --scarcity
python run_ad.py --fewshot-only
python evaluate.py
python make_figures.py
```

Finished runs are skipped, so a run can be stopped and restarted.

## Scores from the paper run

`scores/` holds the score of every test image from the run reported in the paper
(one CSV per method, setting and run; columns: method, setting, run, eval_set, group, file, label, score).
Copy them to `results/scores/` and run `python evaluate.py` to rebuild the tables without training.

## Output

- `results/scores/` – score of every test image
- `results/tables/` – tables (`summary.md`)
- `results/figures/` – figures
- `results/training_logs/` – training curves
- `models/` – trained weights

## License

MIT
