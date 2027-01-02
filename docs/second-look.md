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

- **Where exactly are the cracks?** On a cracked painting the damage model can mark a whole area, with the belt and
  bridle painted there. A second, smaller model sees every pixel and learned to tell cracks from painted lines by
  their shape. Near a solid slab of crack marks, a faint one now only counts if that model agrees. A mark the damage
  model is very sure of still counts by itself.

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

The app asks about 1% of the marked area on Careful and 3% on Thorough. These numbers leave all of that unrepaired.

"Visible" means labelled damage that is clearly lighter or darker than the paint around it. The labels are drawn
wider than most cracks. Counting every labelled pixel, repairs cover less than before (63% instead of 68% on
Careful, and 79% instead of 84% on Thorough). Full results are in `results/second_look.json`.

The table leaves out the last check, holding Thorough back. That happens on 2 of the 49 paintings. On those two,
repairs before the other checks covered 90% and 86% of the visible damage instead of 98%, and repainted 24% and 7% of
the healthy paint instead of 46% and 25%. The 60% limit was chosen after seeing Anthony, one of the 20 real paintings.

## Checking the cracks

Measured on the same 49 paintings, without the question about brushwork. The crack model never saw them: it learned
from cracks and strokes drawn on undamaged Met paintings.

| Rule | Careful: healthy paint repainted | Careful: visible damage repaired | Thorough: healthy | Thorough: damage |
| --- | --- | --- | --- | --- |
| Before | 3.5% | 74.8% | 9.9% | 88.1% |
| Second opinion near solid slabs of marks (used now) | 3.4% | 74.8% | 9.7% | 88.0% |
| Second opinion wherever marks crowd together | 3.3% | 74.7% | 9.6% | 87.9% |
| Second opinion everywhere | 2.8% | 73.1% | 8.9% | 87.4% |
| A stricter cut-off and no crack model | 2.7% | 72.0% | 8.7% | 87.0% |
| Only repair what the crack model finds | 2.3% | 64.1% | 7.9% | 80.9% |

The gain is small on average, because few of these paintings are cracked all over. The rule is for the ones that are,
such as George. There the damage model marks a whole area instead of the cracks in it, which makes a solid slab at
least 44 pixels wide (with the longest side of the photo at 2072). Within 62 pixels of the middle of a slab, and where
marks cover more than 35% of a square around the pixel, a faint mark needs the second opinion.

The first version of the rule had no slab in it. On *Moonlight Marine*, whose many wide cracks are marked as separate
bands, it left the cracks in broken pieces, because the crack model only sees parts of them. The rules with slabs
scored almost the same on the labelled paintings, so we picked the sizes by looking at the marks on George, Anthony,
the Temple and Moonlight. Those four are no longer a fair test of the rule.

The stricter rules save more healthy paint, but on real paintings they left too much damage. The stricter cut-off
lost most of the cracks in *Portrait of a Boy*, and the second opinion everywhere still left visible ones in the
repaired picture. With the first version of the rule, three random starts of the crack model agreed to within 0.2 points. The app
averages all three.

We also let the crack model pick lines to ask about. It called long splits in the wood painted, so the app doesn't
use that answer. Guadalupe, the boy and the youth were looked at while building this too.

### On all 20 real damaged paintings

We compared the app on Careful before and after the change, by eye. Claude did the looking. On nine paintings the
marks are the same as before or differ on less than 0.05% of the picture, so those weren't repaired again.

| Result | Paintings |
| --- | --- |
| Better | George (belt, bridle, horse's head), Anthony (the painted lines on either side of him), Guadalupe a little (rays) |
| About the same | 14 paintings |
| Slightly worse | The oval portrait keeps fine cracks on the coat. *Moonlight Marine* keeps a few short pieces of crack, and *The Presentation in the Temple* a little of its long split |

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
python -m restoration.cracks.practice photos
python -m restoration.cracks.practice make
python -m restoration.cracks.model --seed 0    # about 80 minutes on a GPU, for each of seeds 0, 1 and 2
```

The 20 real damaged paintings are not used for training. Three of them (the youth, George and Guadalupe) were
looked at while building this, so they are not a fair test of it.
