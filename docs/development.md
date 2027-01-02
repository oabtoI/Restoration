# Development guide

How to set up the code, use every part of the app, get the data, train the models and score them.

## Set up

Needs Python 3.10 or newer. No GPU.

```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

The tests use only files in this repository, so they run without downloading the dataset.
Those in `tests/test_page.py` click through the app in Google Chrome, and are skipped without it.

## Use the app

```bash
pip install -e ".[model]"
python -m restoration.app.server
```

A page opens in your browser.

1. **Drop a photo on the page**, or click to choose one. It can be a JPEG, PNG, TIFF or WebP. Export
   iPhone HEIC photos as JPEG first.
2. **Approve the damage.** *Check marks one by one* goes through the marks close up. Say yes or no to
   each, and fix its shape with a lasso or brush. Or click a mark to approve its whole group at once.
   For anything missed, lasso it, paint over it, or choose *Outline an area* and click it.
   *Careful* gives the fewest false alarms. *Thorough* finds more, and suits badly damaged paintings.
   The app learns from your answers. *Approve the likely damage* accepts its guesses.
3. **Press Repair**, then drag the line to compare before and after. A slider undoes yellowed varnish.
4. **See what changed.** Blue areas were recovered from paint that still shows. Orange areas are guesses.
5. **Lost hair, or part of a face?** Mark it and save a notebook that paints a few versions on Kaggle.
   Then open them in the app and pick one, or keep the original. If much of a face is missing, the app
   offers this by itself.
6. **Save** the full-size picture, the change map, or a report of what was suggested, approved and
   changed. Photos over 4000 pixels on the longest side are shrunk to that.

The trained models are included. The first photo also downloads DINOv2 and LaMa, about 180 MB, and
*Outline an area* downloads SAM 2, another 185 MB. Without a GPU, each photo takes a minute or more to
check, and a few minutes to repair if there is a lot to do. The app never uploads
your photo. If you rebuild a lost part, the photo around it goes to Kaggle in the notebook you import.

| What it does | How well | Details |
| --- | --- | --- |
| Finds missing paint and cracks | Finds 77% and 52% of it on paintings it never saw, set to Thorough (F1 of 0.52 and 0.34) | [more-artworks.md](more-artworks.md) |
| Outlines what you click | One click overlaps real missing paint by 0.34 (IoU) on average, so check each outline | [outline.md](outline.md) |
| Leaves healthy paint alone | Wrongly flags 0.3% of it as missing paint, set to Careful | [false-alarms.md](false-alarms.md) |
| Lets you check every mark | Yes or no, close up, with a lasso and brush to fix the shape. Asks if a large area is bare or still painted | [checking.md](checking.md) |
| Finds specks | Ranks a real speck above a look-alike 87% of the time | [specks.md](specks.md) |
| Repairs approved damage | Keeps over 90% of the paint's texture | [repair.md](repair.md) |
| Repairs faded patches | Halves the colour error of the old repair, on made-up haze only | [haze.md](haze.md) |
| Works on real damaged paintings | 8 of 20 repairs worth keeping, judged by eye | [real-paintings.md](real-paintings.md) |
| Asks before repainting brushwork | Thorough repaints 9.6% of healthy paint, down from 10.9%, and still repairs 87% of the visible damage (it was 88%) | [second-look.md](second-look.md) |
| Learns from your approvals | After 10 answers on a painting, wrong guesses about its other marks fall from 32% to 20% on Careful, with a made-up reviewer | [approvals.md](approvals.md) |
| Repairs worn paint | Finds 90% of grey wear and 82% of rubbed threads, set to Thorough, on made-up wear. Still misses some real wear | [wear.md](wear.md) |
| Shows what changed | Labels every repaired pixel as recovered or guessed | [changes.md](changes.md) |
| Undoes yellowed varnish | Removes about a third of the colour error, on made-up varnish only | [varnish.md](varnish.md) |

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

## Rebuilding hair and other lost parts

Where hair or part of a face is gone completely, the app can offer a few versions to pick from,
or you can keep the original. An AI model paints them on Kaggle, from a notebook that the app saves
for you. Every version is labelled as a guess. See [style.md](style.md).

## How damage is scored

- **F1 and IoU** compare predicted and labelled damage, pixel by pixel.
- **Tolerant F1** forgives a shift of a few pixels, because cracks are thin.
- **Three groups** are scored separately: missing paint, thin lines and surface marks.
- **Five folds:** each painting is tested once, by a model that never saw it. Panels from one series
  always stay together, so the model can't recognise a painting's twin. They also count as one when
  working out how sure a score is.
- **`paired_bootstrap`** says whether one model really beats another or just got lucky.

The labels have limits, listed in [label-notes.md](label-notes.md).

## Baselines

Two detectors that learn nothing from the labels, for the trained model to beat. The crack filter
helps a little on thin lines. The unusualness map does no better than chance. See
[baselines.md](baselines.md) for the scores and why.

```bash
pip install -e ".[model]"                    # adds PyTorch
python -m restoration.baselines.evaluate     # about 15 minutes on a laptop-class CPU
python -m restoration.baselines.failures     # pictures of the worst cases, in outputs/
```

## The first trained detector

A small network on top of DINOv2, trained on the ARTeFACT paintings. On paintings it never saw, it
gets an F1 of 0.54 on missing paint and 0.35 on thin lines. See [detector.md](detector.md).
The app uses a later version that also learned from well-kept paintings, to cut down on false alarms.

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
look-alike 87% of the time, where guessing gets 50%. See [specks.md](specks.md).

```bash
python -m restoration.detector.specks --seed 0         # about 20 minutes without a GPU
python -m restoration.detector.specks --seed 1
python -m restoration.detector.speck_test speck_net    # grades the average of the two
```

## Train everything again

After the detector and speck model above:

```bash
python -m restoration.detector.healthy       # well-kept paintings, about 30 minutes and 8 GB
python -m restoration.detector.train --healthy --name detail_net_healthy --steps 1900
python -m restoration.detector.evaluate patch_head detail_net detail_net_healthy
python -m restoration.detector.false_alarms detail_net detail_net_healthy
python -m restoration.varnish.paintings      # downloads about 3 GB
python -m restoration.varnish.model --seed 0 --steps 2500
python -m restoration.varnish.model --seed 1 --steps 2500
python -m restoration.varnish.evaluate
python -m restoration.repair.evaluate
python -m restoration.haze.model --seed 0    # about 15 minutes each
python -m restoration.haze.model --seed 1
python -m restoration.haze.evaluate --group test
python -m restoration.wear.model --seed 0    # about 15 minutes each and 4 GB
python -m restoration.wear.model --seed 1
python -m restoration.wear.evaluate --group test
python -m restoration.app.pack detail_net_healthy    # puts the trained models into the app
python -m restoration.second_look.train      # needs the packed detector
```

Slow steps keep what they made, and carry on from there. If the code, weights or list behind it have changed
since, they stop and name the folder to delete.

Run `restoration.varnish.paintings` before `restoration.detector.healthy --choose`, if you rebuild the
list of well-kept paintings.

## Where things are

```
src/restoration/labels.py            damage classes and groups
src/restoration/metrics.py           scores
src/restoration/splits.py            the five folds
src/restoration/saved.py             keeps slow results, and notices when they are out of date
src/restoration/jpeg.py              makes practice pictures look like museum photos
src/restoration/review_sheet.py      paintings beside their labels
src/restoration/baselines/           crack filter and unusualness map
src/restoration/detector/            the trained detector and the speck model
src/restoration/data/artefact.py     dataset index and loading
src/restoration/data/duplicates.py   same-artwork check
src/restoration/marking/             the speck test page
src/restoration/varnish/             the yellowed varnish model
src/restoration/haze/                the faded patch model
src/restoration/second_look/         tells brushwork from damage, and finds thin splits
src/restoration/wear/                the worn paint model, and the areas of a painting
src/restoration/repair/              lifts haze, recolours worn paint and fills in approved damage
src/restoration/select/              outlines what you click, with SAM 2
src/restoration/app/                 the before-and-after app, with the trained models
src/restoration/era/                 finds paintings from the same time, and tests if they help a fill
src/restoration/real_damage/         runs the app on 20 real damaged paintings
tests/                               run on every push
```

## Licences

ARTeFACT is listed as AFL-3.0, but its images come from many sources that may have their own terms.
This repository stores only a list of the images, never the images themselves.

## Related work

Restoring paintings on a computer is an active research area, and this project is not the first to do it.

- [Physical restoration of a painting with a digitally constructed mask](https://doi.org/10.1038/s41586-025-09045-4)
  (Alex Kachkine, MIT, Nature 2025) also starts from a digital repair. It prints the repair on a thin, removable film
  and fixes that to the real painting. This project only changes a photo, and shares no code with it.
- [DiffuMural](https://arxiv.org/abs/2504.09513) (2025) trains an image generator to repair damaged murals from
  Dunhuang.

This project is about the decisions in between: a person approves or corrects every mark, and each change is labelled as
recovered or guessed.
