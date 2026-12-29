# The second look

The app used to repaint some things the artist put there: a painted chain, rows of dots, white brushstrokes,
the light in an eye. Arianna noticed this on the [real damaged paintings](real-paintings.md) and asked if the
app could understand the picture before repairing it. Now each suspected mark gets a second look.

- **Brushwork or damage?** The app measures every stroke and spot inside the marks: its length, width,
  sharpness, colour, and what it lies on. If it looks more like brushwork than damage, it becomes a separate
  mark called **Might be painted**, for a person to decide. It is repaired only if someone approves it.
- **Only the split itself.** The damage model marks a wide band around a thin split. The app now finds the split
  inside the band and repairs just that, and any flaking that touches it. Anything else in the band that stands out
  also becomes **Might be painted**, so nothing visible is dropped without asking.
- **Long slanted lines.** Wood and canvas mostly split straight up or straight across. A long, straight line at a
  slant may be a painted spear or a horse's reins, so the app asks about those too.

## Test

We used the 49 paintings from ARTeFACT, with hand-drawn damage labels. Each was searched by the one damage
model that never saw it, and judged by a second look that never saw it either. Averages over the paintings:

| | Healthy paint repainted | Visible damage repaired |
| --- | --- | --- |
| Careful, before | 3.9% | 75% |
| Careful, now, if nobody answers | 2.9% | 64% |
| Careful, now, if a person approves the real damage | 2.9% | 75% |
| Thorough, before | 10.9% | 88% |
| Thorough, now, if nobody answers | 7.0% | 74% |
| Thorough, now, if a person approves the real damage | 7.0% | 88% |

The app asks about 13% of the marked area on Careful and 22% on Thorough. On Careful, 37% of that is healthy
paint, and on Thorough 57%. So the questions matter: many of the marks it asks about are real damage.

"Visible" means labelled damage that is clearly lighter or darker than the paint around it. The labels are drawn
wider than most cracks. Counting every labelled pixel, repairs cover less than before even with perfect answers
(63% instead of 68% on Careful, and 79% instead of 84% on Thorough). Full results are in `results/second_look.json`.

## On the 20 real damaged paintings

We ran the app again on the [20 real paintings](real-paintings.md), leaving every question unanswered and worn
paint alone. Judged by eye, by Claude:

- The youth's eye keeps its light. Guadalupe keeps her chain and most of the dots. George keeps the white strokes,
  his spear and most of the bridle. The elderly lady keeps her earrings on Thorough.
- Anthony's hair and background lines are still lost, and so are most of the gold leaves in the elderly lady's hair.
- Several paintings keep more fine cracks than before, because the app now asks about them.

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
