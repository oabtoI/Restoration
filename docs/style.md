# Rebuilding lost paint in the painting's style

**A test outside the app.** `restoration.style` repaints an approved area whose paint is truly gone,
starting with hair. The other repairs continue the paint around a hole, so they can't draw a curl.

**Everything it paints is a guess.** The saved picture says so inside the file, and a second picture
marks the guessed area.

## How it works

1. A person marks the hair, and some paint that is still in good condition.
2. [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) repaints the marked
   area. It is a ready-made model (Apache 2.0). It sees the damaged area with the painting around it,
   the largest clean square of the same painting, and a sentence describing the hair.
3. `style/finish.py` makes the result fit the painting. It keeps the pattern of light and dark that
   still shows through the wear, softens detail that is sharper than in the clean paint, bends down
   glossy highlights, and adds canvas grain.
4. Every pixel outside the marked area is copied from the photo, byte for byte. Tests check this.

## Run it

```bash
pip install -e ".[style]"
python -m restoration.style.rebuild photo.png --area hair.png --clean clean.png \
    --look "dark brown, softly waved" --versions 6
python -m restoration.style.evaluate --group test
```

`hair.png` and `clean.png` are black and white pictures the size of the photo. The first run downloads
about 16 GB. It needs about 14 GB of memory. Without a GPU, one picture took two to three minutes on a
4-core cloud computer. It has not been run on a GPU yet.

## Plan for the app

Not built yet. A rebuild is one of many believable answers, so the app should offer a choice:

1. The person marks an area and describes it in a few words.
2. The app shows a few versions side by side, each from a different seed, plus the original.
3. The person picks one, asks for more, or keeps the original. Nothing changes until they pick.
4. The report records the area as a guess, with the description, the seed, and how many versions were
   offered.

Only guessed areas get versions. Lifting haze or wear is worked out from paint that is still there, so
it has one answer. The open question is where to run the model: it needs about 14 GB of memory, and
three versions took about 9 minutes without a GPU.

## Test

Eight well-kept Met portraits, with heavy made-up wear over the hair, compared with the real hair.
Two others were used to choose the settings. LaMa is the repair the app uses now.

| | Left as it is | LaMa | **Style step** |
| --- | --- | --- | --- |
| Colour error, pixel by pixel (Delta E 2000) | 21.2 | 10.7 | **8.7** |
| Colour error of the average hair colour | 20.1 | 8.4 | **5.2** |
| Broad light and dark kept (1 is perfect) | 0.69 | 0.77 | **0.82** |
| Texture (1 is as textured as the real paint) | 4.35 | 0.70 | **0.90** |

The comparison is not quite even: the style step gets a few words about each hairstyle, written by
someone who had seen the real hair, and LaMa can't use words. LaMa often removes the hair instead.

## What we learned

- **The description matters most.** Told only "the same colour as the hair that still shows", it
  painted grey cloth, and the colour error on the two tuning portraits was 13.8 instead of 5.5.
- **Asking for "no gloss" didn't remove the gloss.** Describing dry, chalky paint looked better.
- **Showing it a clean patch of the painting made no real difference** on those two (5.5 with, 5.4
  without). The painting's own softness and grain come mainly from `finish.py`.
- **A similar portrait as the guide changed the hairstyle**, so it isn't used.

## Limits

- The shape of each curl is invented. Different seeds give different hair.
- Vague colours go wrong: "reddish blond" came out too orange on a Renoir.
- The outline follows the marked area, so a rough mark gives a cut-out edge.
- Only hair has been tested, on made-up wear. Don't use it on faces.
- The hair masks in `data/hair/` came from MediaPipe's segmenter and a quick look, not careful
  drawing.
