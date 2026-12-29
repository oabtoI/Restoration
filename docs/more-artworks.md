# Learning from artworks that aren't paintings

ARTeFACT labels damage on 369 artworks that aren't paintings, such as frescoes, mosaics, photos and
drawings. Only 29 paintings have cracks or scratches, so we tried training on the others too. Every
score below is on paintings the model never saw.

## It didn't help

| Detector | Missing paint F1 | Cracks and scratches F1 | Any damage F1 |
| --- | --- | --- | --- |
| Paintings only (the one in the app) | **0.548** | **0.356** | **0.626** |
| Paintings and other artworks together | 0.500 | 0.324 | 0.611 |
| Other artworks first, then paintings only | 0.520 | 0.338 | 0.625 |

Training on everything together was clearly worse for missing paint, by 0.048 (95% range 0.023 to
0.074), and for cracks, by 0.032 (0.005 to 0.064). Damage seems to look too different on a photo or a
mosaic. The app keeps the detector that learned from paintings only.

## Dirt and stains

Only ten paintings have labelled dirt or stains, so they were all kept for the test. A separate
model learned from the other artworks, with and without stains drawn on well-kept paintings.

| Learned from | Ranking (0.5 is a coin toss) | Stains found | Well-kept paint flagged |
| --- | --- | --- | --- |
| Other artworks | 0.70 (0.56 to 0.82) | 10.5% | 0.6% |
| Other artworks and drawn stains | 0.62 (0.49 to 0.75) | 0.04% | 0.7% |

It misses nearly all real stains, so it isn't in the app. In eight of the ten paintings, dirt and
stains cover less than half a percent of the picture.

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
python -m restoration.detector.stains --prepare
python -m restoration.detector.stains --name real_only --no-drawn
python -m restoration.detector.stains --name real_only --grade
```
