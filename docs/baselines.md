# Baseline results

Two detectors that learn nothing from the damage labels, tested on all 49 ARTeFACT paintings. A
trained model has to beat them to be worth having. Every number is in
[results/baselines.json](../results/baselines.json).

- **Crack filter:** OpenCV's black top-hat, which highlights thin dark lines.
- **Unusualness map:** how far each patch's DINOv2 features are from its closest matches in the same
  painting.

Settings and cut-offs were chosen on four folds and tested on the fifth, so no painting helped
choose its own. Scores are averages over the paintings that have that kind of damage.

| Damage | Paintings | Detector | Ranking | F1 | F1 of marking everything | Gain (95% range) |
| --- | --- | --- | --- | --- | --- | --- |
| Thin lines | 29 | Crack filter | 0.615 | **0.126** | 0.092 | **+0.035** (+0.016 to +0.057) |
| Thin lines | 29 | Unusualness | 0.456 | 0.091 | 0.092 | 0.000 (0.000 to 0.000) |
| Missing paint | 46 | Crack filter | 0.578 | 0.173 | 0.192 | -0.019 (-0.056 to +0.013) |
| Missing paint | 46 | Unusualness | 0.512 | 0.191 | 0.192 | -0.001 (-0.003 to 0.000) |
| Surface marks | 10 | Crack filter | 0.640 | 0.014 | 0.023 | -0.009 (-0.038 to +0.009) |
| Surface marks | 10 | Unusualness | 0.512 | 0.003 | 0.023 | -0.019 (-0.052 to -0.001) |
| Any damage | 49 | Crack filter | 0.584 | 0.217 | 0.234 | -0.017 (-0.054 to +0.016) |
| Any damage | 49 | Unusualness | 0.483 | 0.234 | 0.234 | 0.000 (-0.001 to 0.000) |

**Ranking** is how often a damaged pixel scores higher than a healthy one: 1 is perfect and 0.5 is
chance. **Marking everything** means calling the whole painting damaged. It sounds silly, but it
gets a fair F1 on badly damaged paintings, so an F1 means little until it is compared with this.

Forgiving shifts of up to 3 pixels, with paintings shrunk to at most 2048 pixels, the crack filter
gets 0.211 on thin lines and marking everything gets 0.148.

## What this shows

- **The crack filter finds something real, but not much.** It is the only result clearly better than
  marking everything. It also flags outlines, ship rigging, lace and dark folds, and it can't see
  cracks that are lighter than the paint around them.
- **The unusualness map doesn't find damage.** Checked by eye on three paintings, it lights up faces,
  hands and lettering, because those are what is rare in a painting. Widespread paint loss looks alike
  everywhere, so it counts as normal. The best cut-off it could find was to mark nearly everything.
- **So "unusual" is not the same as "damaged".** The model needs labelled examples to tell a painted
  eye from a hole. The DINOv2 features may still hold that information; this only shows that distance
  between them isn't enough.

## Limits

- There are only 49 paintings, and just 10 with surface marks, so that row says very little.
- Six paintings are panels from one series and look alike, so the ranges are a bit too narrow.
- The labels miss some fine cracks, so some false alarms are really correct. See
  [label-notes.md](label-notes.md).
