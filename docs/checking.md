# Checking the marks

The app only suggests damage. *Check marks one by one* helps a person decide on every suggestion.

- **One at a time, close up.** Groups of marks come one by one, the largest first, with full detail from the photo.
  A group can be split into single marks. A mark that covers a lot of the painting can be split into pieces.
- **Yes, no or skip.** Only a yes gets repaired. For a mark in pieces, only the pieces with a yes do.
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

## Limits

- Shapes are drawn on a copy of at most 1600 pixels, so an edge can be off by a pixel or two on a large photo.
- Going through every mark takes time. It hasn't been timed with real users.
