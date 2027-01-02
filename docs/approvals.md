# Learning from approvals

When someone approves or rejects a mark, the app learns from it. It never approves anything by itself: it
offers *Approve the likely damage*, and draws marks it doubts more faintly.

## How it works

Each mark is described by 26 numbers, such as its size, shape, colour, sharpness, and how sure the damage model was.
A logistic regression, one weight for each number, turns them into a chance that the mark will be approved. It learns
in three steps, and each step moves away from the one before only as far as the answers support:

1. **Before anyone uses it:** 49 ARTeFACT paintings with hand-drawn damage labels.
2. **From earlier paintings:** the answers saved on this computer.
3. **From this painting:** the answers so far, again after every click.

It was as good as boosted trees in a first comparison, needs no extra package, and learns again in a few hundredths
of a second.

**It does not learn from its own guesses.** In a first try, accepting its 15 suggestions made it suggest 120 more.
Now only marks a person clicked count fully. Accepted suggestions and *Say the rest isn't damage* teach nothing on the open
painting, and count for a fifth on later ones. So do marks left without an answer, as a weak "no". Without that,
someone who only ever approves would teach it to approve everything.

## Test

A made-up reviewer approves a mark when at least half of it lies on labelled damage. Every painting is judged by
weights that never saw it, and the marks come from a damage model that never saw it either. "Wrong" is the share of
marks where the app's best guess differs from the reviewer's answer, averaged over the paintings.

| Answers given on the painting itself | 0 | 5 | 10 | 20 | 40 |
| --- | --- | --- | --- | --- | --- |
| Careful, wrong | 32% | 22% | 20% | 18% | 16% |
| Thorough, wrong | 28% | 24% | 22% | 20% | 19% |

This table uses only paintings with at least 60 marks, and checks only marks that were not answered.

| Whole paintings reviewed, starting from nothing | 3 | 5 | 10 | 20 | 35 |
| --- | --- | --- | --- | --- | --- |
| Careful, wrong | 38% | 38% | 35% | 33% | 31% |
| Thorough, wrong | 32% | 30% | 29% | 27% | 26% |

**A different taste.** Another made-up reviewer repairs missing paint but leaves every crack alone. After 10 of their
paintings, wrong guesses fall from 36% to 28% on Careful, and from 25% to 18% on Thorough.

**If every suggestion is accepted**, compared with approving every mark, by area:

| | Damage still repaired | Healthy paint still repainted |
| --- | --- | --- |
| Careful, no answers | 98% | 88% |
| Careful, 10 answers | 95% | 69% |
| Thorough, no answers | 94% | 72% |
| Thorough, 10 answers | 88% | 62% |

The app suggests a mark from a 30% chance up, because Arianna minds leftover damage more than a repair too many.
So look at the faint marks too, above all on Thorough. All numbers are in `results/approvals.json`.

## Limits

- No real person's answers have been tested yet. A real person is less consistent than labels.
- How firmly the weights hold was picked from five settings on these same paintings. Nearby settings did
  about as well.
- It ranks the marks the damage model finds. It doesn't change what that model finds.
- It comes with nothing learned about specks or marks that might be painted. It makes no guesses about those until
  someone has answered some. Faded and worn areas are never guessed.

## What is saved

After *Repair*, with *Learn from my answers* ticked, one file for each photo goes in `data/approvals`, inside the
project's own folder. Git ignores it, and nothing is sent anywhere. *Forget what it learned* deletes the files, and
any that were only half written. Each one holds:

| Name | What it is |
| --- | --- |
| `photo` | A JPEG copy, at most 2072 pixels on the longest side |
| `where`, `ids`, `kinds` | The map of suggested marks, and what each one is |
| `answers`, `clicked` | 1 for yes, 0 for no, -1 for no answer, -2 for an approved mark that was then mostly trimmed away, which teaches nothing, and whether the person clicked it |
| `final` | The exact area that was filled in, after all corrections by hand |
| `unsure` | Pieces of an approved mark that got no answer. They are not in `final`, but nobody called them healthy |
| `features`, `names` | The 26 numbers for each mark |

`final` is there so that the damage model itself can be trained on corrected masks later. The
[20 real damaged paintings](real-paintings.md) are never saved, because they are only for testing.

## Run the test again

```bash
python -m restoration.second_look.train    # once, for the search maps
python -m restoration.approvals.practise   # about 5 minutes the first time
```
