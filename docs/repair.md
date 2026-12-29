# Repair

`restoration.repair.fill` repaints damage from the paint around it. It uses
[LaMa](https://huggingface.co/opencv/inpainting_lama), a ready-made model that fills holes in pictures
(Apache 2.0). We have not trained it on paintings.

**Only approved pixels change.** The rest of the result is copied from the photo, byte for byte, and
tests check this.

Big holes are first sketched on a smaller copy, because LaMa makes mush in the middle of them at full
size. Then the edge is filled again at full size, to hide the seam.

White haze is lifted before anything is filled. See [haze.md](haze.md).

## Test

Real damage has no answer to compare with. So we cut the shapes of real damage out of 20 well-kept Met
paintings, repaired them, and compared the result with the paint that was really there.

| Shape | Repair | Colour error (Delta E 2000) | Texture kept |
| --- | --- | --- | --- |
| Missing paint | OpenCV, the classic method | 4.95 | 47% |
| Missing paint | **LaMa** | **4.58** | **91%** |
| Cracks | OpenCV | 3.57 | 66% |
| Cracks | **LaMa** | **3.37** | **94%** |

In colour, LaMa is only slightly closer: 0.36 better on missing paint (range -0.01 to 0.85, so not
certain) and 0.20 on cracks (0.01 to 0.39). The big difference is texture. OpenCV leaves smooth
smears, and LaMa's repairs look like paint.

## Limits

- A repair is a believable guess, not the artist's original paint. Where a face or a hand is gone, it
  can't know what was there.
- Damage that the detector missed can bleed into a repair next to it. Paint over it in the app first.
- The test shapes cover 1% to 30% of an area. Bigger losses will look worse.
