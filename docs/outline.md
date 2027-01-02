# Outlining what you click

*Outline an area* uses [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-small), a ready-made model
from Meta (Apache 2.0). It outlines whatever is under the click. It doesn't know what damage is, so
nothing is repaired until a person approves the outline.

## How it works

- SAM 2 shrinks what it looks at to 1024 pixels, where small damage almost disappears. So we also show
  it a close-up around the click, a third as wide as the painting.
- The app offers up to six outlines and starts with the one SAM 2 is surest of in the close-up. *Smaller*
  and *Larger* step through the rest. More clicks add a part or leave one out.
- Only pieces that were clicked are kept. SAM 2 likes to add things that look alike, such as the hands
  after a click on the face.
- *Repair only the marks inside* repairs the missing paint, cracks and specks that lie within the outline,
  and cuts them off at its edge. Faded patches and worn paint are left out, because they need a
  different repair.
- *Repaint the whole area* replaces everything inside, good paint included. The app warns about this when
  the area covers more than 3% of the painting.

The outline on screen is exactly what will change, and a test checks this.

## Test

One click in the middle of each of 203 pieces of missing paint, on 35 ARTeFACT paintings. The score is
the overlap with the hand-drawn shape (IoU), from 0 to 1. Small pieces cover less than 0.05% of a painting.

| SAM 2 size | First outline | Best outline offered | Best, small pieces | Best, larger pieces |
| --- | --- | --- | --- | --- |
| Tiny | 0.29 | 0.36 | 0.22 | 0.48 |
| Small | 0.30 | 0.36 | 0.22 | 0.49 |
| Base plus | 0.27 | 0.34 | 0.19 | 0.48 |
| **Small, with a close-up (the app)** | **0.34** | **0.43** | **0.34** | **0.52** |

The app also makes each outline 3 pixels wider, to cover the soft edge of damage. The last row was scored
without that. The test now includes it, but has not been run again.

The close-up raises the first outline by 0.04 (95% range 0.01 to 0.08). Part of the gain in the best
outline comes from offering more of them. The larger model took twice as long to read a painting and did
no better.

**One click is often not enough.** Even the best outline offered covers the hand-drawn shape well (IoU of
0.5 or more) only 39% of the time. Use a few clicks, or the brush, for awkward shapes.

```bash
python -m restoration.select.evaluate    # about 20 minutes without a GPU
```

## Speed

On a 4-core computer without a GPU, getting ready took about 4 seconds, the first click in a new spot
under 2 seconds, and later clicks near it about 0.1 seconds. It has not been timed on a Mac.

## Groups of marks

Marks are put in one group when they are the same kind, on the same part of the painting (from
`restoration.wear.areas`) and near each other. On a worn portrait set to Thorough, 256 marks became 35
groups. Each faded patch and each worn area is always its own group. Grouping has not been tested on many paintings, and the
parts are found without training, so a group can sometimes cross from one thing to another.

## Limits

- Several clicks and *Smaller* or *Larger* were tried by hand, not scored.
- Only missing paint was scored, not cracks or worn areas.
- Settings such as the size of the close-up were chosen on 52 of the same pieces, so the score may be
  slightly high.
