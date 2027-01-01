# Paintings from the same time

The idea for version 2: when a part of a painting is gone, look at undamaged paintings from the same
time that look alike, and use them to guide the repair. This page covers two questions. The first is
answered, the second isn't yet. Nothing here is in the app.

## Can a search find paintings from the right time?

Yes, often enough to be useful. Nothing was trained for this. A ready-made model turns each painting
into a list of numbers, and the search picks the closest lists. The library holds 429 dated paintings
from The Met. No artist is in both the library and the paintings that are looked up.

"Right time" means that the dates are at most 25 years apart. The score is the share of the 10
closest paintings that are from the right time.

| Search | Looked up | Right time | At random |
| --- | --- | --- | --- |
| DINOv2, which the app already uses | 71 paintings, to choose the model | 32% | 18% |
| CSD, made to compare styles | 71 paintings, to choose the model | 58% | 18% |
| CSD, final score | 102 other paintings | 46% (41% to 51%) | 17% |

The final score is lower than the first one, and it is the one to trust. Guessing a date from the 10
closest paintings is 31 years off in half of the cases. Always guessing the same year is 131 years
off.

The limits: most of the library is European or American, and all of it was photographed by one
museum. The [authors of CSD](https://github.com/learn2phoenix/CSD) also say that the published model
doesn't quite reach the scores in their paper.

## Does it help a repair?

Not known yet. `restoration.era.guided` hides a part of 20 undamaged paintings and fills each hole in
five ways: with no help, with the date in words, with a random painting from the same time, with the
painting that looks most alike, and with the one that looks most alike from the same time. Each fill
is made from three random starts and compared with the real paint. The last two ways pick the same
painting in 14 of 20 cases, so this test can't say much about the difference between those two.

If the last way doesn't beat having no help, it isn't worth building.

## Run it

```
python -m restoration.varnish.paintings                   # the paintings, about 3 GB
python -m restoration.era.search --group test
python -m restoration.era.guided --plan                   # writes splits/era_fills.json
python -m restoration.era.notebook era-test.ipynb         # a notebook for a free Kaggle GPU
python -m restoration.era.guided --score FOLDER           # the unpacked result
```
