# Gesso

Finds damage in photos of old paintings, then repairs only what you approve.

**[Try the demo](https://gesso-demo1.vercel.app)**. It runs in your browser with museum paintings that were repaired in advance.

> **Work in progress.** Gesso works from start to finish, but it's still being improved. See [what's next](#whats-next).

## How it works

1. **Find.** Gesso marks missing paint, cracks, specks and worn or faded areas.
2. **Approve.** You say yes or no to each mark, and can fix its shape.
3. **Repair.** Only approved areas are repaired. You can also reduce yellowed varnish across the whole picture.
4. **Check.** A map shows which repairs came from paint that still shows, and which are guesses.

## Results so far

- Finds 77% of missing paint and 52% of cracks on paintings it never saw, on its Thorough setting ([details](https://github.com/oabtoI/restoration/blob/before-and-after/docs/more-artworks.md)).
- In an early test on 20 real damaged paintings, 8 repairs were worth keeping, judged by eye ([details](https://github.com/oabtoI/restoration/blob/before-and-after/docs/real-paintings.md)).

## Run it on your own photos

You need Python 3.10 or newer, but no GPU. The full app is on the `before-and-after` branch.

```bash
git clone -b before-and-after https://github.com/oabtoI/restoration.git
cd restoration
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[model]"
python -m restoration.app.server
```

A page opens in your browser. The first photo also downloads about 180 MB of models, and each photo takes a few minutes.

## What's next

**Known gaps**
- Find dirt and stains, which it can't do yet.
- Stop mistaking details the artist painted for damage.
- Fill large holes without blurring.

**Ideas being explored**
- Borrow matching pieces from the same painting or artist.
- Let you redraw a wrong outline in a repair by hand.
- Rebuild lost faces without needing Kaggle.
- Guide repairs by the painting's era.

## Built with

Python, PyTorch, DINOv2, SAM 2 and LaMa. The detectors are trained on [ARTeFACT](https://huggingface.co/datasets/danielaivanova/damaged-media), a set of damaged artworks with hand-drawn labels.

To train or test the models, see the [development guide](docs/development.md).
