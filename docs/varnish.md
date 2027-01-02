# Yellowed varnish

Old varnish turns yellow and dulls a painting. This model guesses how yellow the varnish is, and a
slider undoes as much of it as you choose. The slider starts at zero.

## How it works

- Light passes through varnish twice. Old varnish swallows mostly blue, some green and little red, and
  adds a little haze. `varnish/colour.py` describes that with four numbers.
- A small network looks at the photo and guesses those four numbers. Fixed maths then undoes them, so
  the model can shift colours but can never add or remove details.
- It learned from 497 paintings from The Met, each with made-up varnish of a random strength. A
  quarter were left as they were, so that it also learned to do nothing.

## Test

123 paintings, all but 3 by artists it never saw. (Those 3 are by people who were listed under two names.
Without them the scores differ by at most 0.04.) The number is the colour error left (Delta E 2000): 0 is
identical, and around 1 is barely visible side by side.

| Made-up varnish | Left as it is | Grey world | White patch | Usual colours | **Varnish model** |
| --- | --- | --- | --- | --- | --- |
| None | 0.0 | 10.6 | 8.0 | 5.6 | **0.75** |
| Light | 2.9 | 11.7 | 10.1 | 6.0 | **2.5** |
| Medium | 5.8 | 12.9 | 13.1 | 7.0 | **3.6** |
| Heavy | 8.0 | 13.4 | 15.7 | 7.7 | **5.2** |

Grey world and white patch are the classic automatic colour corrections. They assume that a picture
should average out to grey, or that its brightest part is white. Neither is true of most paintings, so
they do more harm than leaving the painting alone. "Usual colours" shifts each picture to the average
colour of the training paintings.

- It improved 97% of paintings with medium varnish and 99% with heavy varnish, but only 60% with light.
- It is careful: it takes off about three quarters of a medium varnish, and half of a heavy one.
- On untouched photos it changes naturally warm paintings (1.3) more than cool ones (0.3).

## Limits

- **It has not been tested on real varnish.** We found no before-and-after cleaning photos that we
  could download and use. Real varnish varies more than ours.
- A photo alone can't always separate old varnish from warm paint. That is why a person decides.
- The Met's photos are our "clean" examples, but some of those paintings have old varnish themselves.
- It assumes the same varnish over the whole picture. Patchy varnish is only undone on average.
