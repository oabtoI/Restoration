# Worn paint

Old paint can be rubbed thin, grey and grainy without having a hole in it. The app used to miss this, or
fill it from the paint around it, which erased the painted shadows. It now has a **Worn paint** kind. The rule
is to keep the painter's style, and remove only the grey and the broken texture:

- **The shading stays.** Broad light and dark keep their pattern. Nothing is made lighter on purpose. Paint
  that the grey made too pale is brought back down.
- **The grey becomes paint colour**, borrowed from clean parts of the same painting that show the same kind
  of thing at the same brightness. DINOv2 judges what is alike.
- **Rough grain is calmed**, but edges such as eyelids and lips are kept.

- **Surviving colour stays.** Grey can't turn brown paint blue. If flecks of blue still show, no brown is
  brought in there or close by.
- **Bare threads are filled.** Rubbing can take the paint right off the raised threads of the canvas. Only
  those spots are filled, by [LaMa](repair.md), from the paint left between them, so a face crossed by bare
  threads keeps its features. This happens only where the pattern runs in streaks across and down, as
  threads do. Without that check, it mistook painted arms and hair for bare canvas.

Thin wear is changed a little and thick wear a lot. A slider makes the repair weaker or stronger. The change
map shows recoloured and filled paint as guessed.

## Whole areas

The app splits a painting into a few areas, such as the head, the clothes and the background. All the wear in one
area is one mark, so a worn background is a single choice. When at least 40% of the background is worn, the app
suggests repairing all of it in one go. It never does this without approval.

## The model

`restoration.wear.model` is a small network that guesses how worn the paint is at every point. It reads
DINOv2's description of the picture, which we don't train, the colours, and how grainy the surface is. It
learned only from wear we made up, laid over about 570 Met paintings: a grey, grainy layer, or paint rubbed
off along the threads, or both. The app averages two networks.

## Test

We laid made-up wear over Met paintings by artists the model never saw. The app found the wear by itself, set
to Thorough, and repaired 40 paintings with each kind. We compared the results with the real paint.

| Repair | Colour error, grey wear | Colour error, rubbed threads |
| --- | --- | --- |
| Left as it is | 11.8 | 9.0 |
| Fill the worn area, given its exact outline | 11.2 | 11.0 |
| **This repair, finding the wear by itself** | **8.5** | **5.6** |

The errors are Delta E 2000. This repair beats leaving the wear by 3.3 on grey wear (range 2.3 to 4.3) and by
3.4 on rubbed threads (range 2.1 to 4.8). It got closer to the real colours on 90% of the paintings with grey
wear and 73% of those with rubbed threads, and made the rest no better or worse. It also keeps the broad light
and dark closer to the real painting (0.89 and 0.91, where 1 is perfect) than filling does (0.69 and 0.70).

On all 123 test paintings, 3 of them by artists it did see under another name:

| Setting | Grey wear found | Rubbed threads found | Clean paintings with a false alarm |
| --- | --- | --- | --- |
| Careful | 86% | 61% | 0% |
| Thorough | 90% | 82% | 0.8% |

This test left out one step of the app, which joins the areas behind the subject. So the shares found may be a
little low. The program now does that step too, but has not been run again.

We chose the settings on other paintings. An earlier version was scored on these same 123, though, so they are
not completely fresh.

## Real paintings

We also looked at 20 real damaged paintings from museums, none of them used for training. They showed three
faults that made-up wear had hidden: a green blanket turned red, a blue sky turned brown, and painted arms
were taken for bare canvas. All three are fixed, and the first two were checked with the full repair at full size. Because those fixes were checked on these paintings, they are no longer a
fair test of these faults.

- It finds the worn blanket and a rubbed sky on Careful. On Thorough it marks four more paintings, but one of
  those marks is on a healthy face.
- **It still misses the clearest real case**, a dark background rubbed down to the canvas, and a worn panel.
- The thread filling has not been seen to work on a real painting yet. None of the 20 set it off.

## Limits

- **Lost detail does not come back.** Worn hair gets darker and less grey, but its strands aren't redrawn.
- An error of 9 is still easy to see side by side. On grey wear, about a quarter of the damage is removed.
- Grey patches in pale skies and clouds are mostly left, because nothing is made lighter.
- Bare patches among surviving colour are left as they are, or for the other repairs. A grey with a blue tint
  can also be mistaken for surviving blue, and then keeps it.
- The made-up wear in the test follows the same recipe as the practice wear, and real wear is harder. The model
  often guesses it as thinner than it looks, which is why the slider goes past the usual strength.
- The 40% rule was chosen by looking at one portrait.
- The areas are rough. Part of the neck can end up with the clothes or the background.
- If almost all of the paint is worn, there is nothing clean to borrow from, so the app says so and stops.

```bash
python -m restoration.wear.model --seed 0    # about 15 minutes each and 4 GB of memory
python -m restoration.wear.model --seed 1
python -m restoration.wear.evaluate --group test
```
