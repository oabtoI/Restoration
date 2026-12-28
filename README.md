# Restoration

Finds damage in photographs of historical paintings, then repairs only what a person approves.

**Status:** milestone 2 of 7. The first trained detector finds missing paint and cracks far better than the
simple baselines, and a separate small model finds specks. Dirt and stains are still to do.

## Set up

Needs Python 3.10 or newer. No GPU.

```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

The tests use only files in this repository, so they run without downloading the dataset.

## Data

We use [ARTeFACT](https://huggingface.co/datasets/danielaivanova/damaged-media): 418 images of
damaged artworks with hand-drawn labels, of which 49 are paintings.

| Command | What it does | Needed? |
| --- | --- | --- |
| `python -m restoration.data.artefact` | Downloads about 4 GB and lists every artwork | Only to rebuild |
| `python -m restoration.data.duplicates` | Finds photos of the same artwork | Only to rebuild |
| `python -m restoration.splits` | Divides the paintings into five test groups | Only to rebuild |
| `python -m restoration.review_sheet` | Saves each painting beside its labels | To look at the data |

The results of the first three are already saved in `data/` and `splits/`.

Load one painting:

```python
from restoration.data.artefact import load, read_index

painting = next(r for r in read_index() if r.is_painting)
image, labels = load(painting)  # downloads one file of about 150 MB the first time
```

## Testing on specks

ARTeFACT has very few specks on paintings, so we build our own test from 30 public-domain paintings
from [The Met](https://metmuseum.github.io). A page shows one small mark at a time and asks if it's a
speck.

```bash
python -m restoration.marking.specks
```

There are 129 marks, a few seconds each. Answers are saved in `data/speck_answers.json` as you go:

```bash
git add data/speck_answers.json
git commit -m "Answer speck questions"
git push
```

A detector passes if it gives higher scores to the marks a person called specks than to the ones
they didn't. The marks were found by a simple filter, not by the detector being tested, and include
look-alikes such as cracks and painted highlights. Ten are asked twice, to see how steady the
answers are. This can't show how many specks a detector misses that the filter missed too.

Use the answers only for testing, never for training.

An earlier version asked for specks, dirt and stains to be painted over by hand on 60 larger areas
(`restoration.marking.server`, saved in `data/marks/`). The brush was too coarse for marks a few
pixels wide, and 58% of the average area ended up marked, so those are kept but not used for scoring.

## How damage is scored

- **F1 and IoU** compare predicted and labelled damage, pixel by pixel.
- **Tolerant F1** forgives a shift of a few pixels, because cracks are thin.
- **Three groups** are scored separately: missing paint, thin lines and surface marks.
- **Five folds:** each painting is tested once, by a model that never saw it. Panels from one series
  always stay together, so the model can't recognise a painting's twin.
- **`paired_bootstrap`** says whether one model really beats another or just got lucky.

The labels have limits, listed in [docs/label-notes.md](docs/label-notes.md).

## Baselines

Two detectors that learn nothing from the labels, for the trained model to beat. The crack filter
helps a little on thin lines. The unusualness map does no better than chance. See
[docs/baselines.md](docs/baselines.md) for the scores and why.

```bash
pip install -e ".[model]"                    # adds PyTorch
python -m restoration.baselines.evaluate     # about 15 minutes on a laptop-class CPU
python -m restoration.baselines.failures     # pictures of the worst cases, in outputs/
```

## The first trained detector

A small network on top of DINOv2, trained on the ARTeFACT paintings. On paintings it never saw, it
gets an F1 of 0.54 on missing paint and 0.35 on thin lines. See [docs/detector.md](docs/detector.md).

```bash
pip install -e ".[model]"
python -m restoration.detector.train --network detail_net    # about 1 hour without a GPU
python -m restoration.detector.train --network patch_head    # the simpler version, 15 minutes
python -m restoration.detector.evaluate patch_head detail_net
python -m restoration.detector.pictures detail_net           # saved in outputs/
```

Close other programs first: the largest paintings need about 8 GB of memory.

## The speck model

The main detector shrinks paintings, which almost erases specks. A separate small model works at full
size and learns from specks we draw ourselves. On the speck test it ranks a real speck above a
look-alike 87% of the time, where guessing gets 50%. See [docs/specks.md](docs/specks.md).

```bash
python -m restoration.detector.specks --seed 0         # about 20 minutes without a GPU
python -m restoration.detector.specks --seed 1
python -m restoration.detector.speck_test speck_net    # grades the average of the two
```

## Where things are

```
src/restoration/labels.py            damage classes and groups
src/restoration/metrics.py           scores
src/restoration/splits.py            the five folds
src/restoration/review_sheet.py      paintings beside their labels
src/restoration/baselines/           crack filter and unusualness map
src/restoration/detector/            the trained detector and the speck model
src/restoration/data/artefact.py     dataset index and loading
src/restoration/data/duplicates.py   same-artwork check
src/restoration/marking/             the speck test page
tests/                               run on every push
```

## Licences

ARTeFACT is listed as AFL-3.0, but its images come from many sources that may have their own terms.
This repository stores only a list of the images, never the images themselves.
