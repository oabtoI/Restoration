# Faded patches

A white haze over old paint, from blanched varnish, bloom or mould, isn't a hole. Some of the paint still
shows through. The app used to miss these patches, so it filled the cracks on them with the white around
them. It now finds them, and repairs them in two ways at once:

- **Thin haze is lifted.** Fixed maths removes the white and brings back the paint that is there.
- **Thick haze is filled** by [LaMa](repair.md), which copies only from paint outside the patch. The
  result is a believable guess.

Lifting alone leaves blotches where the haze is thick. Filling alone erases faces that still show through.

## The model

`restoration.haze.model` is a small network that guesses how thick the haze is at every point, and its
colour. It reads DINOv2's description of the picture, which we don't train, and a small copy of it. It
learned only from haze we made up, laid over about 570 Met paintings. Some have cracks, and a quarter
have no haze at all. The app averages two networks.

## Test

We laid made-up haze and cracks over Met paintings by artists the model never saw, repaired 24 of them,
and compared the result with the real paint. All repairs were told where the cracks are.

| Repair | Colour error (Delta E 2000) | Texture kept |
| --- | --- | --- |
| Left as it is | 17.7 | |
| Fill only the cracks, as the app did before | 19.0 | 79% |
| Fill the whole patch, given its exact outline | 11.0 | 67% |
| **Lift and fill, finding the haze by itself** | **10.1** | **73%** |

It beats filling only the cracks by 8.8 (range 6.1 to 11.8). Its lead over filling the whole patch is 0.9
(range 0.0 to 1.8), so that one is not certain. An error of 10 is still easy to see side by side.

On all 123 test paintings, 3 of them by artists it did see under another name:

| Setting | Haze found | Clean paintings with a false alarm |
| --- | --- | --- |
| Careful | 86% | 0% |
| Thorough | 91% | 6% |

The settings for when to lift and when to fill were chosen on other paintings, and by looking at one real
damaged portrait.

## Limits

- **It rebuilds cloth and background better than faces and figures.** Under medium or thick haze, a face is
  painted over with what is around it, even if you can still make it out. Don't approve those patches.
- The haze in this test is made up, by the same recipe as the practice haze. Real haze is likely to be
  harder. We have only tried one real painting, and that was by eye.
- White clouds, collars and glare from a lamp can look like haze. That's why each patch waits for approval.
- Haze broken up by dense dark cracks is often underestimated. Paint over what is left in the app.
