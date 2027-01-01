# Checking the marks

The app only suggests damage. *Check marks one by one* helps a person decide on every suggestion.

- **One at a time, close up.** Groups of marks come one by one, the largest first, with full detail from the photo.
  A group can be split into single marks. A mark that covers a lot of the painting can be split into pieces.
- **Yes, no or skip.** Only a yes gets repaired. For a mark in pieces, only the pieces with a yes do.
- **Bare, or still painted?** Brown paint covered in dark spots and bare wood look nearly the same to the damage model.
  For a large, spotted mark of missing paint, the app asks. *Bare* repairs all of it. *Still painted* repairs only the
  small spots, and treats cracks marked right beside it the same way. Repair waits until each approved one has an answer.
- **Fix the shape.** A lasso and a brush add to a mark or remove from it. *Undo shape* goes back up to 15 steps.
- **Hide the colours** to see the paint underneath.

At the end, the app says how many answers are missing, and reminds the person to look for damage it never marked.

The report says how much was trimmed from the marks and how much was added by hand.

## What was checked

- Tests check that trimmed paint stays exactly as it was in the photo, and that what is painted back is repaired.
- We also ran it in a real browser on the portrait of a youth from the
  [real paintings](real-paintings.md): split a group, split a large mark, trimmed one piece, and repaired two. Every
  pixel shown as approved was repaired. Outside it, 120 of about 1.5 million pixels on screen also changed, because the
  screen shows a smaller copy.

## Why it asks if an area is bare

On the painting of Saint Anthony, the model marked most of the healthy brown background as missing paint. The repair then
wiped out the painted bands and left a dark smear. On four undamaged paintings that we turned brown, the model marked 0
to 1% of the sound paint. With dark spots added as well, it marked 90 to 100%. A rule about colour, looking again with
the spots smoothed away, and a short retraining with made-up spots all failed to fix it.

With *Still painted* for all five large marks, the share of the photo that gets repaired falls from 36% to 16%. By eye,
most of the bands are kept and the smear is gone. Some flaking is left, and the left bands have small gaps.

Anthony was used to find the problem, so he isn't a fair test. On five other real paintings, the app asks about 0 to 4
marks on Careful and 0 to 7 on Thorough. Whether people can answer correctly from a photo hasn't been tested.

## Limits

- *Still painted* leaves larger losses alone, because they can look like broad brushstrokes. Add those with the lasso.
- It expects the spots to be either all darker or all lighter than the paint around them.
- In a very small photo, a spot is only a pixel or two wide and may be missed.

- Shapes are drawn on a copy of at most 1600 pixels, so an edge can be off by a pixel or two on a large photo.
- Going through every mark takes time. It hasn't been timed with real users.
