# False alarms: calling healthy paint damaged

The first detector learned only from badly damaged paintings, so it often called painted highlights,
shadows and edges missing paint. We taught it what isn't damage in two ways:

- **Well-kept paintings.** 120 oil paintings on canvas from The Met, nearly all made in or after 1650
  (27 of the 190 we use had no date the program could read, and a few of those are older). Their
  paint is nearly all there, so the model is told that nothing is missing.
- **Copied damage.** Two thirds of them also get patches of real missing paint copied from ARTeFACT.
  Otherwise the model could cheat by learning that museum photos never have damage.

## Test

50 more well-kept paintings, by artists no model trained on. Each is tested as it is, where anything
flagged is a false alarm, and again with real missing paint copied onto it. A model never saw the
ARTeFACT paintings that its copied damage came from.

| | First detector | New, thorough | **New, careful** |
| --- | --- | --- | --- |
| Healthy paint wrongly flagged | 0.98% | 0.89% | **0.26%** |
| Worst painting | 4.9% | 10.6% | 2.4% |
| Copied holes found | 49% | 70% | 53% |
| Overlap with the copied damage (IoU) | 0.44 | 0.58 | **0.63** |
| Missing paint F1 on ARTeFACT | 0.537 | 0.548 | 0.494 |

- **Thorough** uses the cut-off that scores best on badly damaged paintings. The app's Thorough
  setting has since been made [more sensitive](more-artworks.md), so it flags more than this table.
- **Careful** raises the cut-off until 20 other healthy paintings are nearly silent.

The careful setting has about a quarter of the false alarms of the first detector (0.72 points
fewer, 95% range 0.46 to 1.00) and finds about as many holes. The price is a lower score on badly
damaged paintings (0.043 lower, range 0.015 to 0.072, which counts panels of one series apart and so is
a little too narrow). The thorough setting finds clearly more holes,
but has about as many false alarms as before. The app offers both.

Scores for all kinds of damage are in
[results/detail_net_healthy.json](../results/detail_net_healthy.json). Any damage went from 0.610
to 0.626, but that isn't a clear gain: its range, 0.000 to 0.032, touches zero now that panels of one
series count as one. Missing paint and thin lines didn't clearly change either.

The app averages all five trained detectors. On the same 50 healthy paintings its careful setting
flags 0.34% as missing paint (half of the paintings are below 0.11%) and 0.32% as cracks.

## Limits

- "Healthy" was judged from the material and date, not by a conservator. Some of what counts as a
  false alarm may be real wear, and real cracks are likely among the 0.32%.
- Old wooden panels and gold backgrounds are not in this test, and are harder. On the 30 paintings of
  the speck test, which include some, the first five detectors together flagged 4.5% as missing paint
  and the app's careful setting flags 2.5%. Some of that is real wear.
- Specks have their own test, in [specks.md](specks.md). It has not been repeated on whole healthy
  paintings.
