# Rebuilding lost paint in the painting's style

**A test outside the app.** `restoration.style` repaints an approved area whose paint is truly gone,
starting with hair. The other repairs continue the paint around a hole, so they can't draw a curl.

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
picture. The trained file isn't in git; `python -m restoration.style.recover --steps 2400` makes it in
about half an hour. **The wear in this test is made up**, and one real portrait isn't proof.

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
  same or slightly better, so it is now off unless asked for. The painting's own softness and grain
  come from `finish.py`.
- **The hairline needs its own step.** Fading the hair out made a pale halo. Repainting a strip and
  running `finish.py` on it left a flat brown band. Repainting the strip and fading it in at both
  sides worked. This was judged by eye, on one portrait.
- **A similar portrait as the guide changed the hairstyle**, so it isn't used.

## Limits

- The shape of each curl is invented. Different seeds give different hair.
- Vague colours go wrong: "reddish blond" came out too orange on a Renoir.
- The outline follows the marked area, so a rough mark gives a cut-out edge.
- Only hair has been tested, on made-up wear. Don't use it on faces.
- The hair masks in `data/hair/` came from MediaPipe's segmenter and a quick look, not careful
  drawing.
