# Finding specks

Tested on marks from 30 paintings from The Met: 66 that a person called specks and 52 look-alikes they
said were not. One more was left out because they weren't sure. The score is how often a real speck is
ranked above a look-alike: 0.5 is guessing and 1 is perfect.

| Model | Score | 95% range |
| --- | --- | --- |
| Main detector | 0.39 | 0.26 to 0.53 |
| Main detector, also trained on drawn specks | 0.49 | 0.34 to 0.65 |
| **Separate speck model** | **0.87** | 0.79 to 0.94 |

The two detector rows use its surface marks output. The numbers are in `results/specks_*.json`.

## Why the main detector failed

It shrinks each painting to 2072 pixels on its longest side. That roughly halves the Met photos, so
a speck 4 pixels wide becomes 2. Drawing fake specks onto its training paintings didn't fix that, and
made its score for any damage slightly worse (0.592, from 0.610). We keep the original detector for
cracks and missing paint.

## How the speck model works

- It is a small network that looks at the photo at full size, never shrunk.
- It sees how each pixel differs from the colour around it, so specks look alike on dark and light paint.
- It learns only from specks we draw onto the ARTeFACT paintings. We know exactly where those are, so
  nobody has to label them. The answers from the speck test are never used for training.
- Areas with real damage are left out, because we don't know whether they have specks on them.

Trained twice from different random starts, it finds 74% and 75% of drawn specks on 10 paintings
kept out of training, and wrongly flags 0.13% and 0.15% of clean paint. The speck test uses the average
of the two.

## Where it goes wrong

At a cut-off of 0.5 it catches 53% of the real specks and wrongly flags 8% of the look-alikes.

- It misses specks in crowded, noisy areas, some long thin ones, and some larger or brownish ones.
- It is fooled by small painted dots, such as beads, and by brush strokes along an edge.

## Limits

- The test was not fully blind. We looked at ten of its marks while working out why the main detector
  failed, before building this model. The model was then tested once and not changed.
- 118 marks is a small test, which is why the range is wide.
- Four pairs of marks lie so close together that the ring on the page holds both, so it isn't certain
  which one was judged. New tests keep marks at least 30 pixels apart.
- The marks were picked by a simple filter, so specks that filter missed are not tested.
- It has not been scored on dirt or stains.
- The app runs it beside the main detector. The two have not been scored together.
