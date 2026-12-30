# What changed, and what is a guess

After a repair, the app can show and save which parts of the picture it changed. Every repaired pixel
gets one of two labels:

- **Recovered:** worked out from paint that still shows in the photo at that spot, such as paint under
  thin haze. The colours are still an estimate.
- **Guessed:** painted in to look like the paint around it. Nobody can tell from the photo what was there.

A pixel that mixes the two counts as guessed, however small the guess.

## What you can save

- **Change map:** the full-size picture in pale grey, with recovered areas in blue and guessed areas in
  orange. A key is added underneath.
- **Report:** one page that opens in any browser, and can be printed. It holds the pictures, what was
  suggested, what a person approved, how each change was made and what it was based on. It also records
  the original file's name, size and fingerprint, to show later whether a file is the same one.

The report describes the last repair that was run, not marks clicked since.

## How it stays complete

`restoration.repair.record` keeps one number for each pixel, saying how it was made. If a repair changes a
pixel without recording how, the photo is put back there. Tests check this.

To add a new kind of repair, describe it in `How` and `METHODS`, write its number wherever it changes a
pixel, and finish with `recorded`. The app, map and report pick it up. If one repair runs after another,
join them with `first.then(second)`, which keeps every guess a guess.

## Limits

- Removing yellowed varnish shifts every colour in the picture. The report says so, but the map only shows
  repairs.
- "Recovered" depends on a model's estimate of how thick the haze is, so it can be wrong.
- The labels say where a colour came from. They don't say how likely it is to be right.
- This is a digital preview. No conservator has checked the report or its wording.
