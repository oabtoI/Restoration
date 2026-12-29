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
4-core cloud computer.
