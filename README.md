# Global Wheat Detection (CS5131)

Find every wheat head in a photo of a wheat field. Data is from Kaggle's
[Global Wheat Detection](https://www.kaggle.com/competitions/global-wheat-detection) competition.

The main question is whether a detector still works on fields it has never seen. So we
split the data by source (which farm or country it came from), not by random image.

## Run it

You need Python 3 and a Kaggle account.

1. Accept the competition rules: https://www.kaggle.com/competitions/global-wheat-detection/rules
2. Make an API token at https://www.kaggle.com/settings and save it to `~/.kaggle/access_token`
3. Run:

```bash
./setup.sh
```

This sets up a Python env, downloads the data (about 600 MB) and runs the tests.

Then train:

```bash
.venv/bin/python train.py --split loso:ethz_1
```

`--split` can be:
- `loso:<source>` trains on the other dev sources and tests on that one (`arvalis_1`, `arvalis_2`, `ethz_1`, `inrae_1`, `rres_1`)
- `naive` is a random 80/20 split, used for comparison
- `test` trains the final model on all five dev sources. It never scores the test set

Results go in `runs/`. For a quick check that everything works, add
`--epochs 1 --max-train-images 16 --max-val-images 8`.

To train without scoring, add `--no-eval`. This saves `model.pt` but no predictions, so run
`predict.py` afterwards. It is always on for `--split test`.

## Predictions

Unless scoring is off, `train.py` saves the last epoch's boxes to `predictions.json` in the run
folder. For a run that only has `model.pt`:

```bash
.venv/bin/python predict.py runs/<run folder>
```

Boxes are `[x1, y1, x2, y2]` in pixels, with no score cut-off applied. The model itself drops
boxes that score 0.05 or lower.

## Scoring

`evaluate.py` scores a saved `predictions.json` with the Kaggle metric (`wheat/metric.py`), and adds
precision, recall, F1 and count errors. It reads the ground truth from `train.csv` and stops unless
the image ids are exactly the ids of that run's validation fold: no duplicates, nothing missing,
nothing extra. An image where the model found nothing still has to be in the file.

```bash
.venv/bin/python evaluate.py runs/<run folder>
```

The learned model is always scored at a 0.5 confidence cutoff. The cutoff is not tuned on
validation or test data.

### Cross-validation score

`crossval.py` takes one finished run per held-out source (`arvalis_1`, `arvalis_2`, `ethz_1`,
`inrae_1`, `rres_1`), scores each on its own source, and averages the five scores:

```bash
.venv/bin/python crossval.py --runs runs/cv --train --epochs <number>   # trains missing folds first
.venv/bin/python crossval.py --runs runs/cv                             # only scores
```

`--runs` must hold exactly one full-size run per fold, all trained with the same settings. It writes
`cv_summary.csv` and `cv_summary.json` there.

### Final test set

Do this once, after the models and all settings are final:

```bash
.venv/bin/python train.py --split test --epochs <final number>
.venv/bin/python test.py runs/<test run folder>/model.pt --confirm-final
```

`test.py` predicts the 759 test images, checks their ids, and scores them at the 0.5 cutoff. It
writes `final_test/predictions.json` and `final_test/results.json`, and refuses to run again once
`results.json` exists. Commit `final_test/` so the rest of the team sees it. (`predict.py
--final-test` also still works, but it is not needed: `test.py` makes the predictions itself.)

## Training-set-size study

```bash
.venv/bin/python study.py --splits loso:ethz_1
```

This trains on 100, 200, 400, 800 and 1559 images, with 2000 steps each, so the sizes differ
in data and not in training time. With the same seed, each larger set contains the smaller
ones. Each run is scored once, at the end. If it stops, run the same command again and it
skips the finished sizes. It writes `summary.csv` and `learning_curve.png` to `runs/study/`.

We also ran it on the other four folds (not in the report) with

```bash
.venv/bin/python study.py --splits loso:arvalis_1 loso:arvalis_2 loso:inrae_1 loso:rres_1 --out runs/study_loso
```

and their summary is in `results/study_loso_summary.csv`.

## Classical baseline

`baseline.py` finds heads with a colour index, a threshold and watershed (no learning, just tuned
settings). To score it like the model, convert each run first:

```bash
.venv/bin/python baseline.py --split loso:ethz_1
.venv/bin/python baseline_predictions.py runs/baseline_loso_ethz_1_<time> --out runs/baseline_cv
.venv/bin/python crossval.py --runs runs/baseline_cv
```

## Naive vs LOSO

```bash
.venv/bin/python leakage.py --naive runs/<naive run> --cv runs/cv --out runs/leakage
.venv/bin/python plot_leakage.py --model "Faster R-CNN" --naive runs/leakage/leakage_per_source.csv \
    --loso runs/cv/cv_summary.csv --out figures/leakage.png
```

`leakage.py` scores each source with the naive model and with the model that never saw it. The
`paired` columns only use images both scored, so the gap there is just from the training data.

## Figures

```bash
.venv/bin/python draw_examples.py runs/<run folder>                  # best / median / worst per source
.venv/bin/python draw_examples.py runs/<run folder> --ground-truth   # same images, labels only
.venv/bin/python layers.py runs/<run folder>/model.pt --image-id 50ee1a4fc
```

## Error analysis

```bash
.venv/bin/python error_analysis.py --runs runs/cv_20ep --out runs/error_analysis
```

Reads only the five LOSO folds (never the test set) and writes every number in the report's error
analysis section, both figures and example images of the worst errors.

## Augmentation

`train.py --augment` adds random flips, a random zoom-in crop and color jitter to the training
images only (`wheat/augment.py`). It is off by default, so none of the main results use it.
One run used it, after the final model was trained: LOSO `arvalis_2` with `--augment` scored 0.410,
against 0.36 without (`results/aug_loso_arvalis_2.txt`).

## Final model charts

```bash
.venv/bin/python analysis.py --final final_test/predictions.json --baseline runs/baseline_raw/<baseline test run> --out figures/final
```

Test set scores, score vs IoU threshold, precision vs recall, score per test farm and predicted vs
labelled counts. `plot_summary.py`, `plot_farms.py` and `plot_runs.py` make the comparison bar charts.

## Main results

All runs: 20 epochs, batch size 4, learning rate 0.005, seed 5131, 0.5 cutoff, last epoch.

| Split | Faster R-CNN | Classical baseline |
|---|---|---|
| LOSO, mean of 5 folds | 0.499 | 0.119 |
| Naive 80/20 | 0.663 | 0.122 |
| Final test (759 images, scored once) | 0.563 | 0.087 |

Final test details (precision 0.872, recall 0.864, F1 0.868, count MAE 2.37, RMSE 3.21) are in
`final_test/results.json`. To reproduce the LOSO number:

```bash
.venv/bin/python crossval.py --runs runs/cv_20ep --train --epochs 20
```

## Compute budget

- Five LOSO folds, 20 epochs each: about 10 hours on one NVIDIA RTX 3060 Ti
- Naive split, 20 epochs: 3.7 hours on one NVIDIA T4 (Kaggle)
- Training-set-size study on `ethz_1`, five runs of 2000 steps: about 3 hours on one NVIDIA T4 (Kaggle)
- Final test model, one 20-epoch run on all 2,614 development images: about 1 hour on one NVIDIA RTX 3090 Ti
- Training-set-size study on the other four folds: about 2.7 hours on the same RTX 3090 Ti
- Augmentation run on `arvalis_2`: under an hour on the same RTX 3090 Ti

The RTX 3090 Ti ran from 14:51 to 19:45 on 2 December, about 5 hours including an extra-seed run that
was stopped early. About 22 GPU-hours in total.

## Splits

These are fixed in `splits/splits.json` (seed 5131).

- Test set: `arvalis_3` and `usask_1`, 759 images (22.5%).
- The other 5 sources are for training and leave-one-source-out folds.
- 49 images have no boxes, so they have no source label. They are left out of every split.

## Code

- `wheat/annotations.py` reads the boxes from `train.csv`
- `wheat/splits.py` makes the splits
- `wheat/dataset.py` is the PyTorch dataset
- `wheat/metric.py` is the Kaggle score (mean precision over IoU 0.5 to 0.75)
- `wheat/model.py` is Faster R-CNN from torchvision
- `wheat/predictions.py` saves and loads predictions
- `train.py` trains and scores the model
- `predict.py` makes predictions from a saved model
- `evaluate.py` scores saved predictions (Kaggle score, precision / recall / F1, count errors, drawing)
- `crossval.py` averages the five leave-one-source-out fold scores
- `test.py` scores the final model on the frozen test set, once
- `study.py` runs the training-set-size study
- `baseline.py` is the classical baseline
- `baseline_predictions.py` turns a baseline run into `predictions.json`
- `leakage.py` and `plot_leakage.py` compare the naive split with LOSO
- `draw_examples.py` and `layers.py` make the example pictures
- `analysis.py`, `plot_summary.py`, `plot_farms.py` and `plot_runs.py` make the result charts
- `error_analysis.py` makes the error analysis numbers and figures
- `wheat/augment.py` is the optional training augmentation

Some of this is adapted from other people's code. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The data itself isn't in this repo. Kaggle's rules don't allow sharing it.

## Report

The final report is [`report/report.pdf`](report/report.pdf). Its LaTeX source is in `report/`
(official CVPR template). Build it with `latexmk -pdf main.tex` inside that folder.
