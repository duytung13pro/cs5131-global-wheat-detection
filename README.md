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
boxes that score 0.05 or lower. To score a file, read it with `load_predictions` from
`wheat/predictions.py`, which adds the ground truth. Then pass it to `calculate_final_score`.

### Final test set

Do this once, after the models and all settings are final:

```bash
.venv/bin/python train.py --split test --epochs <final number>
.venv/bin/python predict.py runs/<test run folder> --final-test
```

This saves the test predictions without showing a score, and won't replace them if they
already exist. Score them once, in the final evaluation.

## Training-set-size study

```bash
.venv/bin/python study.py --splits loso:ethz_1
```

This trains on 100, 200, 400, 800 and 1559 images, with 2000 steps each, so the sizes differ
in data and not in training time. With the same seed, each larger set contains the smaller
ones. Each run is scored once, at the end. If it stops, run the same command again and it
skips the finished sizes. It writes `summary.csv` and `learning_curve.png` to `runs/study/`.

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
- `study.py` runs the training-set-size study

Some of this is adapted from other people's code. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The data itself isn't in this repo. Kaggle's rules don't allow sharing it.
