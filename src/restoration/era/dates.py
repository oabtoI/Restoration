"""Read The Met's written dates, such as "ca. 1657" or "mid-15th century", as a span of years."""

import re

ROUGH = 10  # years added on each side of a date that says "ca." or "probably"
THIRDS = {"early": (0, 33), "mid": (33, 66), "late": (66, 99)}
PARTS = {"first half": (0, 49), "second half": (50, 99), "first quarter": (0, 24)}
PARTS |= {"second quarter": (25, 49), "third quarter": (50, 74), "last quarter": (75, 99)}
PARTS |= {"fourth quarter": (75, 99)}


def read_years(text: str | None) -> tuple[int, int] | None:
    """The first and last year a painting may be from, or None if the date can't be read."""
    text = (text or "").lower()
    if re.search(r"\b(b\.?\s?c|a\.?\s?d)\b", text):  # far older than the paintings compared here
        return None
    if re.search(r"\bstyle\b", text):  # "15th century style" is from any later time
        return None
    spans = [_century(found, text) for found in re.finditer(r"(\d{1,2})(?:st|nd|rd|th)", text)]
    for found in re.finditer(r"\b(1[0-9]{3})(?:(s)\b|\s?[–-]\s?(\d{1,2})\b(?!\d))?", text):
        year, decade, end = int(found[1]), found[2], found[3]
        last = year + 9 if decade else year
        if decade and year % 100 == 0:  # "1600s" is a century
            last = year + 99
        if end:  # "1475–99" or "1905–8"
            last = year - year % 10 ** len(end) + int(end)
        spans.append((year, max(year, last)))
    if not spans:
        return None
    first, last = min(s[0] for s in spans), max(s[1] for s in spans)
    if re.search(r"\bca\b|probably|possibly|about|\?", text) and "century" not in text:
        first, last = first - ROUGH, last + ROUGH
    return first, last


def _century(found: re.Match, text: str) -> tuple[int, int]:
    start = 100 * (int(found[1]) - 1)
    before = text[: found.start()].split(",")[-1].split("–")[-1]
    for words, (a, b) in (PARTS | THIRDS).items():
        if words in before:
            return start + a, start + b
    return start, start + 99


def years_apart(a: tuple[int, int], b: tuple[int, int]) -> int:
    """The gap between two spans, or 0 if they overlap."""
    return max(0, a[0] - b[1], b[0] - a[1])


def middle(years: tuple[int, int]) -> float:
    return sum(years) / 2
