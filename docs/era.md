# Paintings from the same time

The idea for version 2: when a part of a painting is gone, look at undamaged paintings from the same
time that look alike, and use them to guide the repair. This page covers two questions. The search
works, but guiding the repair with what it finds made the repairs worse. Nothing here is in the app.

## Can a search find paintings from the right time?

Yes, often enough to be useful. Nothing was trained for this. A ready-made model turns each painting
into a list of numbers, and the search picks the closest lists. The library holds 429 dated paintings
from The Met. No artist is in both the library and the paintings that are looked up, except for
one of the first 71, which two painters made together. That moves its scores by at most 1 point.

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

No. `restoration.era.guided` hid a part of 20 undamaged paintings and filled each hole in five ways,
from three random starts each, and compared the fills with the real paint. LaMa is there for
comparison. The brackets hold the likely range of the difference from no help.

| Fill | Looks different (lower is better) | Difference from no help | Closer than no help |
| --- | --- | --- | --- |
| No help | 0.233 | | |
| The date in words | 0.238 | +0.005 (0.001 to 0.009) | 8 of 20 |
| A random painting from the same time | 0.307 | +0.074 (0.028 to 0.125) | 7 of 20 |
| The painting that looks most alike | 0.272 | +0.038 (0.018 to 0.059) | 5 of 20 |
| The most alike from the same time | 0.282 | +0.049 (0.024 to 0.080) | 3 of 20 |
| LaMa | 0.305 | +0.071 (0.039 to 0.107) | 2 of 20 |

The model copies things out of the painting it is shown: a beard onto a young woman, a seated woman
onto a ship, two figures onto a boy's face. The rule set before the test was that the last way had to
beat no help to be worth building. It didn't, so it won't be built in this form.

With no help, the fills have a problem of their own. Most young faces came back old and wrinkled.
One possible cause is the sentence the model is given, which starts with "An old master painting".
That is a guess and hasn't been tested.

The holes were large, and many covered most of a face. The test says nothing about small losses. The
most alike painting was also the most alike from the same time in 14 of 20 cases, so the test can't
separate those two ways.

## Run it

```
python -m restoration.varnish.paintings                   # the paintings, about 3 GB
python -m restoration.era.search --group test
python -m restoration.era.guided --plan                   # writes splits/era_fills.json
python -m restoration.era.notebook era-test.ipynb         # a notebook for a free Kaggle GPU
python -m restoration.era.guided --score FOLDER           # the unpacked result
```
