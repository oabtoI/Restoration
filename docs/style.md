# Rebuilding lost paint in the painting's style

`restoration.style` repaints an approved area whose paint is truly gone,
such as hair or part of a face. The other repairs continue the paint around a hole, so they can't
draw a curl or a mouth.

**Everything it paints is a guess.** The saved picture says so inside the file, and a second picture
marks the guessed area.

## How it works

1. A person marks the hair, and some paint that is still in good condition.
2. [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) repaints the marked
   area. It is a ready-made model (Apache 2.0). It sees the damaged area with the painting around it,
   and a sentence describing the hair.
3. `style/finish.py` makes the result fit the painting. It keeps the pattern of light and dark that
   still shows through the wear, softens detail that is sharper than in the clean paint, bends down
   glossy highlights, and adds canvas grain.
4. `style/hairline.py` is an extra step for the version you pick. It repaints a thin strip across the
   line between the hair and the skin, so the hair doesn't stop in a straight line.
5. Every pixel outside the marked area, and the strip if you use it, is copied from the photo, byte
   for byte. Tests check this.

## Run it

```bash
pip install -e ".[style]"
python -m restoration.style.rebuild photo.png --area hair.png --clean clean.png \
    --look "dark brown, softly waved" --versions 6
python -m restoration.style.hairline outputs/style/photo-5.png --strip strip.png --area hair.png
python -m restoration.style.evaluate --group test
```

`hair.png`, `clean.png` and `strip.png` are black and white pictures the size of the photo. The first run downloads
about 16 GB. It needs about 14 GB of memory. Without a GPU, one picture took two to three minutes on a
4-core cloud computer. On a free Kaggle T4, six versions took 19 minutes, including the download.
The T4 ran out of memory at 1024 pixels, so the pictures were painted at 768 and enlarged.

### Hair under heavy wear

`style/worn.py` first runs `style/recover.py`, a small network trained on Met paintings with made-up
wear. It works out the broad colours under the wear, and the painting model paints over those instead
of over the wear. On the eight test portraits the colour came out 8.6 off, against 21.2 for the worn
picture. The trained file is in `app/weights/`; `python -m restoration.style.recover --steps 2400`
makes it again in about half an hour. **The wear in this test is made up**, and one real portrait isn't proof.

### Two fills, and how the app chooses

LaMa is the usual fill. It suits specks, cracks and plain areas such as sky or cloth, where the
painting model invents things. But it smears a face. `style/choose.py` picks the painting model for
losses that cover at least a tenth of a clearly visible face, and LaMa keeps the rest. The person
isn't asked to choose a fill. The change map and report still mark both as guesses, and the report
says how each was made.

For the painting model's losses, `style/holes.py`:

1. fills them with LaMa first, and shows the model the whole face but not the loss itself,
2. fits what it painted to the colours of the paint that survives nearby, and
3. copies the surface of that paint onto it: cracks, canvas weave and fine brushwork
   (`style/surface.py`).

On eight Met faces with made-up holes, used for tuning, the difference from the real paint fell from
0.343 with LaMa to 0.302 (a DINOv2 distance, lower is better). On 13 other faces, showing the whole face put
the eyes, nose and mouth about 40% closer to where they really were. That was one try for each face.

### On a Mac with 8 GB

`style/painter_mac.py` runs the same model with its weights rounded to 4 bits, a 2.3 GB download,
through Apple's MLX. **It has not run on a Mac yet**, so its speed and memory there are unknown. On a
Linux computer, with the heavy arithmetic handed to PyTorch, it painted nearly the same picture as
`painter.py` from the same seed. It can only use a sentence that was read ahead of time on a larger
computer, with `python -m restoration.style.painter_mac words.safetensors`.

```bash
pip install -e ".[mac]" && pip install --no-deps "mflux==0.25.0"
```

## In the app

A rebuild is one of many believable answers, so the app offers a choice:

1. The person paints over the lost hair and describes it in a few words. If the hair meets the face,
   they also paint a thin strip along the hairline.
2. The app saves a Kaggle notebook with that part of the photo inside it (`style/notebook.py`). The
   app never uploads anything itself. The person imports the notebook on Kaggle and runs it.
3. The notebook paints two to six versions and saves them in `hair-versions.zip`
   (`style/versions.py`). It takes about half an hour on a free GPU.
4. The app opens that file, fits each version into the full-size photo, and shows them beside the
   original. Nothing changes until the person picks one, and they can switch or go back at any time.
5. The change map shows the hair as guessed. The report gives the description, how many versions were
   offered, and which one was picked.

For a jaw, a sleeve or anything else, the person paints over the part, and the description is
optional. After a repair, the app also looks for a face that lost a tenth or more. If there is one,
it offers to paint that part and marks it by itself. This handles one face at a time.

The file only opens on the photo it was made for. It holds everything the app needs, so the app can
be closed while Kaggle works. If you repair the painting again after opening the versions, the picked
version stays on top.

Only lost hair gets versions. Lifting haze or wear is worked out from paint that is still there, so it
has one answer.

## Test

Eight well-kept Met portraits, with heavy made-up wear over the hair, compared with the real hair.
Two others were used to choose the settings. LaMa is the repair the app uses now.

| | Left as it is | LaMa | Style step, here | Style step, Kaggle | Kaggle, no clean patch |
| --- | --- | --- | --- | --- | --- |
| Colour error, pixel by pixel (Delta E 2000) | 21.2 | 10.7 | 8.7 | 9.2 | 9.1 |
| Colour error of the average hair colour | 20.1 | 8.4 | 5.2 | 5.8 | 5.7 |
| Broad light and dark kept (1 is perfect) | 0.69 | 0.77 | 0.82 | 0.79 | 0.80 |
| Texture (1 is as textured as the real paint) | 4.35 | 0.70 | 0.90 | 0.90 | 0.90 |

The comparison is not quite even: the style step gets a few words about each hairstyle, written by
someone who had seen the real hair, and LaMa can't use words. LaMa often removes the hair instead.

## What we learned

- **The description matters most.** Told only "the same colour as the hair that still shows", it
  painted grey cloth, and the colour error on the two tuning portraits was 13.8 instead of 5.5.
- **Asking for "no gloss" didn't remove the gloss.** Describing dry, chalky paint looked better.
- **Showing it a clean patch of the painting didn't help.** Without it, the scores on Kaggle were the
  same or slightly better, so it is now off unless asked for (`--reference`). That was decided on
  these eight portraits, so the last column is no longer a clean test. The painting's own softness and grain
  come from `finish.py`.
- **The hairline needs its own step.** Fading the hair out made a pale halo. Repainting a strip and
  running `finish.py` on it left a flat brown band. Repainting the strip and fading it in at both
  sides worked. This was judged by eye, on one portrait.
- **A similar portrait as the guide changed the hairstyle**, so it isn't used.

## Limits

- The shape of each curl is invented. Different seeds give different hair.
- Vague colours go wrong: "reddish blond" came out too orange on a Renoir.
- The outline follows the marked area, so a rough mark gives a cut-out edge.
- Hair and faces have been tested, on made-up damage. Hands and folds haven't.
- **A rebuilt face is not the sitter's.** The model paints a believable face, not the one that was
  there. We first ruled faces out for that reason. Now they are allowed, but only as versions that a
  person picks from, and they are always marked as guesses. Say so wherever you show the picture.
- Fitting versions into a very large photo (4000 pixels) takes up to 40 seconds for each one.
- The hair masks in `data/hair/` came from MediaPipe's segmenter and a quick look, not careful
  drawing.
