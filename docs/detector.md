# The first trained detector

A newer version, with fewer false alarms, is in [false-alarms.md](false-alarms.md).

Tested on all 49 ARTeFACT paintings, each by a model that never saw it. F1 averages over the
paintings that have that kind of damage. All numbers are in
[results/patch_head.json](../results/patch_head.json) and
[results/detail_net.json](../results/detail_net.json).

| Damage | Paintings | Marking everything | Crack filter | Patch head | Detail net |
| --- | --- | --- | --- | --- | --- |
| Missing paint | 46 | 0.192 | 0.173 | 0.390 | **0.537** |
| Thin lines | 29 | 0.092 | 0.126 | 0.187 | **0.346** |
| Surface marks | 10 | 0.023 | 0.014 | 0.005 | 0.023 |
| Any damage | 49 | 0.234 | 0.217 | 0.473 | **0.610** |

Gain of the detail net, with a 95% range:

| Damage | Over the crack filter | Over the patch head |
| --- | --- | --- |
| Missing paint | +0.364 (+0.285 to +0.431) | +0.147 (+0.094 to +0.195) |
| Thin lines | +0.220 (+0.146 to +0.297) | +0.160 (+0.108 to +0.211) |
| Surface marks | +0.009 (-0.010 to +0.038) | +0.018 (0.000 to +0.044) |
| Any damage | +0.393 (+0.323 to +0.453) | +0.137 (+0.096 to +0.175) |

## How it works

DINOv2 is used as it is, not trained. It describes each 14-pixel patch at two scales: close up, and
wider for context.

- **Patch head** is a single layer on those descriptions, the simplest thing that could work.
- **Detail net** also looks at the picture itself, at a longest side of 2072 pixels, because a crack
  is thinner than a patch.

For each test fold, the next fold only chooses the cut-off, and the model trains on the other three.
Both networks were built before their test scores were seen, and were not changed afterwards.

## What this shows

- **DINOv2 does recognise damage.** The unusualness map used the same features and did no better than
  chance. A single trained layer ranks missing paint above healthy paint 86% of the time. The
  information was there, but it takes labelled examples to pick it out.
- **Fine detail matters, for both kinds of damage.** The detail net clearly beats the patch head.
- **It can't find specks, dirt or stains.** Only 10 paintings have them, and its score is the same as
  marking everything. A separate model now finds specks: see [specks.md](specks.md).

## Where it goes wrong

Seen in the best, middle and worst pictures for each group:

- It misses large areas of bare, light-coloured ground that look like a painted background.
- It misses tiny flecks of missing paint.
- It mistakes shiny highlights on metal, and sometimes hands or eyes, for damage.
- It misses very fine cracks on pale cloth.

## Limits

- Each network was trained once per fold. Another random start would give slightly different scores.
- The ranges cover which paintings were picked, not that randomness.
- The test paintings come from the same collection as the training ones. Photos taken another way may
  score lower.
- The warm-up on artificial cracks has not been tried yet.

## Time

On 4 CPU cores with no GPU: about 6 minutes to prepare the paintings, then about 12 minutes to train the
detail net for one fold on 2 cores, so about an hour for all five.
