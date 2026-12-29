# Worn paint

Old paint can be rubbed thin, grey and grainy without having a hole in it. The app used to miss this, or
fill it from the paint around it, which erased the painted shadows. It now has a **Worn paint** kind. The rule
is to keep the painter's style, and remove only the grey and the broken texture:

- **The shading stays.** Broad light and dark keep their pattern. Nothing is made lighter on purpose. Paint
  that the grey made too pale is brought back down.
- **The grey becomes paint colour**, borrowed from clean parts of the same painting that show the same kind
  of thing at the same brightness. DINOv2 judges what is alike.
- **Rough grain is calmed**, but edges such as eyelids and lips are kept.

Thin wear is changed a little and thick wear a lot. A slider makes the repair weaker or stronger. The change
map shows recoloured paint as guessed.

## Whole areas

The app splits a painting into a few areas, such as the head, the clothes and the background. All the wear in one
area is one mark, so a worn background is a single choice. When at least 40% of the background is worn, the app
suggests repairing all of it in one go. It never does this without approval.

## The model

`restoration.wear.model` is a small network that guesses how worn the paint is at every point. It reads
DINOv2's description of the picture, which we don't train, the colours, and how grainy the surface is. It
learned only from wear we made up, laid over about 570 Met paintings. The app averages two networks.

## Test

We laid made-up wear over Met paintings by artists the model never saw. The app found the wear by itself and
repaired 40 of them, and we compared the result with the real paint.

| Repair | Colour error (Delta E 2000) | Shading kept |
| --- | --- | --- |
| Left as it is | 11.8 | 0.87 |
| Fill the worn area, given its exact outline | 11.2 | 0.69 |
| **Recolour, finding the wear by itself** | **8.9** | **0.89** |

Shading kept is how closely broad light and dark follow the real painting, where 1 is perfect. Recolouring
beats leaving it by 2.9 (range 1.9 to 3.9) and filling by 2.3 (range 1.3 to 3.4). It got closer to the real
colours on 85% of the paintings, so on about one in seven it made them worse.

On all 123 test paintings:

| Setting | Wear found | Clean paintings with a false alarm |
| --- | --- | --- |
| Careful | 86% | 0% |
| Thorough | 91% | 0% |

On the 81 paintings used to check the settings, Thorough had a false alarm on 2.5%.

## Limits

- **Lost detail does not come back.** Worn hair gets darker and less grey, but its strands aren't redrawn.
- An error of 9 is still easy to see side by side. It removes about a quarter of the damage, not all of it.
- Grey patches in pale skies and clouds are mostly left, because nothing is made lighter.
- The wear in this test is made up, by the same recipe as the practice wear. We have only tried one real
  portrait, by eye, and the model guessed its wear as thinner than it looks. That is why the slider goes
  past the usual strength. The 40% rule was also chosen by looking at that portrait.
- The areas are rough. Part of the neck can end up with the clothes or the background.
- If almost all of the paint is worn, there is nothing clean to borrow from, so the app says so and stops.

```bash
python -m restoration.wear.model --seed 0    # about 15 minutes each and 4 GB of memory
python -m restoration.wear.model --seed 1
python -m restoration.wear.evaluate --group test
```
