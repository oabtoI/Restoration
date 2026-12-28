# What the ARTeFACT labels look like

Notes from looking through all 49 paintings next to their labels, plus four areas at full size.
They matter because no model can score better than the labels allow.

- **Crack labels are wider than the cracks.** In the two areas checked closely, cracks a few pixels
  wide sit inside strokes about 8 to 12 pixels wide. A model that traces cracks exactly would lose
  points, so we also report `tolerant_f1`.
- **Some damage is not labelled.** The finest cracks and some specks have no label. A model that
  finds them is marked wrong.
- **Fine paint loss is outlined loosely.** On the portrait of a man in a red cap
  (id ending `b9flf9g8`), small losses are circled together with the healthy paint between them.
- **Empty space can count as missing paint.** The white area around a torn fragment (`5c2ua02m`)
  and a wide border (`ziec2jfm`) are both labelled as damage.
- **Stickers count as damage in ARTeFACT.** They are the only labelled damage in two paintings
  (`geqi8bns`, `jhmxuf7a`), so those two have no score for our three damage groups.

To make the comparison pictures yourself, run `python -m restoration.review_sheet`. They are not
stored here because the source images may carry their own terms.
