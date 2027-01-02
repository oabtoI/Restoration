# The second look

The app used to repaint some things the artist put there: a painted chain, rows of dots, white brushstrokes,
the light in an eye. Arianna noticed this on the [real damaged paintings](real-paintings.md) and asked if the
app could understand the picture before repairing it. Now each suspected mark gets a second look.

- **Brushwork or damage?** The app measures every stroke and spot inside the marks: its length, width,
  sharpness, colour, and what it lies on. Only when it is almost sure that something is brushwork does it make a
  separate mark called **Might be painted**, which is repaired only if someone approves it. Anything it is unsure
  about stays a normal mark.
- **Only the split itself.** The damage model marks a wide band around a thin split. The app now finds the split
  inside the band and leaves out the plain paint around it. Anything in the band that stands out is still repaired.
- **Long slanted lines.** Wood and canvas mostly split straight up or straight across. A straight line at a slant
  that is at least half as long as the photo may be a painted spear, so the app asks about it.

- **Holding Thorough back.** A repair is copied from the paint around it. If Thorough would repair more than 60% of
  a photo, there is too little left to copy, so it shows Careful's marks instead and says so.

## Test

We used the 49 paintings from ARTeFACT, with hand-drawn damage labels. Each was searched by the one damage
model that never saw it, and judged by a second look that never saw it either. Averages over the paintings:

| | Healthy paint repainted | Visible damage repaired |
| --- | --- | --- |
| Careful, before | 3.9% | 75% |
| Careful, now | 3.5% | 75% |
| Thorough, before | 10.9% | 88% |
| Thorough, now | 9.6% | 87% |

These numbers were made when panels of one series could be split between learning and judging. That changes them by
at most 0.6 points. They will be made again the next time the second look is trained.

The app asks about 1% of the marked area on Careful and 3% on Thorough. These numbers leave all of that unrepaired.

"Visible" means labelled damage that is clearly lighter or darker than the paint around it. The labels are drawn
wider than most cracks. Counting every labelled pixel, repairs cover less than before (63% instead of 68% on
Careful, and 79% instead of 84% on Thorough). Full results are in `results/second_look.json`.

The table leaves out the last check, holding Thorough back. That happens on 2 of the 49 paintings. On those two,
repairs before the other checks covered 90% and 86% of the visible damage instead of 98%, and repainted 24% and 7% of
the healthy paint instead of 46% and 25%. The 60% limit was chosen after seeing Anthony, one of the 20 real paintings.

## The first version was too cautious

It asked about 13% of the marked area on Careful and 22% on Thorough, and left it all alone until someone answered.
Arianna compared it with the older version on the [20 real paintings](real-paintings.md), with no questions
answered: 1 was better, 4 were the same and 15 were worse, nearly always because more damage was left. So the app now
repairs whatever it is unsure about.

On the same 20 paintings, by Claude's eye, the damage is repaired again. Anthony keeps his hat, hand and dots, and
George's horse keeps its legs and he keeps his spear. What the cautious version saved elsewhere is partly lost again:
some of Guadalupe's chain and rays, and the elderly lady's earrings and gold leaves.

## What we tried and left out

We first tried finding the subject, using two ready-made models (Grounding DINO and SAM 2) that find faces, eyes,
hands and objects. They worked well on old paintings. But being more careful only there didn't save the chain and
dots, which are on a border, or the strokes on a hill. It also needed two more downloads and up to two minutes
for each photo. The second look needs no download.

## Train it again

```bash
pip install -e '.[model,learn]'
python -m restoration.second_look.train    # about 25 minutes the first time
```

The 20 real damaged paintings are not used for training. Three of them (the youth, George and Guadalupe) were
looked at while building this, so they are not a fair test of it.
