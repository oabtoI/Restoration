# Learning from artworks that aren't paintings

ARTeFACT labels damage on 369 artworks that aren't paintings, such as frescoes, mosaics, photos and
drawings. Only 29 paintings have cracks or scratches, so we tried training on the others too. The
scores are on paintings the model never saw, except in the part about dirt and stains.

## It didn't help

| Detector | Missing paint F1 | Cracks and scratches F1 | Any damage F1 |
| --- | --- | --- | --- |
| Paintings only (the one in the app) | **0.548** | **0.356** | **0.626** |
| Paintings and other artworks together | 0.500 | 0.324 | 0.611 |
| Other artworks first, then paintings only | 0.520 | 0.338 | 0.625 |

Training on everything together was clearly worse for missing paint, by 0.048 (95% range 0.021 to
0.075), and for cracks, by 0.032 (0.004 to 0.064). Damage seems to look too different on a photo or a
mosaic. The app keeps the detector that learned from paintings only.

## Dirt and stains

Only ten paintings have labelled dirt or stains, so they were all kept for the test. A separate
model learned from the other artworks, with and without stains drawn on well-kept paintings.

| Learned from | Ranking (0.5 is a coin toss) | Stains found | Well-kept paint flagged |
| --- | --- | --- | --- |
| Other artworks | 0.70 (0.56 to 0.82) | 10.5% | 0.6% |
| Other artworks and drawn stains | 0.62 (0.49 to 0.75) | 0.04% | 0.7% |

**These scores are not clean.** Some practice pictures had patches of missing paint copied from the ten
test paintings, and told the model that nothing in those patches is a stain. The program no longer does
that, but the model has not been trained and tested again.

It misses nearly all real stains, so it isn't in the app. In eight of the ten paintings, dirt and
stains cover less than half a percent of the picture.

## Teaching DINOv2 about paintings

`notebooks/teach_dinov2_on_paintings.ipynb` let DINOv2 study 942 Met paintings without labels
(DIET-CP), then trained the detector on the old and new versions with three random starts each. The
new version was worse:

| F1 on unseen paintings | Original DINOv2 | After studying paintings | Change (95% range) |
| --- | --- | --- | --- |
| Any damage | 0.602 | 0.532 | -0.069 (-0.109 to -0.035) |
| Missing paint | 0.515 | 0.500 | -0.015 (-0.050 to +0.017) |
| Cracks and scratches | 0.349 | 0.227 | -0.122 (-0.153 to -0.093) |

It did learn its own task: it named the right painting for 94% of the crops. A likely reason, which
we haven't tested, is that a crack doesn't help to tell which painting a crop came from, so the model
learned to ignore it. The app keeps the original DINOv2.

Up to ten of the 942 paintings are also in our tests on real damage or hair. So the version that studied
them must not be scored on those tests. The program now leaves them out.

## A more sensitive Thorough setting

Thorough used to be the cut-off with the best F1. Now it uses the best F2, which counts a miss as
worse than a false alarm. On unseen damaged paintings:

| | Old cut-off | New cut-off |
| --- | --- | --- |
| Missing paint found | 63% | 77% |
| Cracks and scratches found | 42% | 52% |
| Share of missing paint marks that are right | 55% | 44% |
| Share of crack marks that are right | 39% | 30% |

On the 50 well-kept paintings, Thorough now marks 2.4% of healthy paint as missing (it was 0.9%) and
1.0% as cracks (it was 0.3%). Careful hasn't changed.

## Run it

```
python -m restoration.detector.others
python -m restoration.detector.train --healthy --others --steps 2600 --name detail_net_others
python -m restoration.detector.train --healthy --start detail_net_others --steps 800 --name detail_net_tuned
python -m restoration.detector.evaluate detail_net_healthy detail_net_others detail_net_tuned
python -m restoration.detector.stains --prepare    # about 20 minutes
python -m restoration.detector.stains --name real_only --no-drawn
python -m restoration.detector.stains --name real_only --grade
```
