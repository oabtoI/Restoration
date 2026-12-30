"""Grade a detector on marks that a person called a speck or not a speck.

    python -m restoration.detector.speck_test detail_net    # the main detector
    python -m restoration.detector.speck_test speck_net     # the separate speck model

The marks are on 30 paintings from The Met that no model was trained on. A good detector gives
higher scores to the specks than to the look-alikes. See docs/development.md for how
the marks were chosen.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from restoration.baselines.unusualness import load_model
from restoration.detector.model import NETWORKS
from restoration.detector.prepare import Prepared, prepare
from restoration.detector.specks import RUN_DIR as SPECK_RUN_DIR
from restoration.detector.specks import SpeckNet, find_specks
from restoration.detector.train import RUNS_DIR, predict
from restoration.marking.crops import load_crop, load_painting
from restoration.marking.spots import Spot, read_answers, read_spots

CACHE_DIR = Path("outputs/detector/met")
RESULTS_DIR = Path("results")
OUTPUTS = ("surface_marks", "any_damage")
REACH = 6  # pixels of the full-size painting around the middle of a mark


def prepared_painting(object_id: int, backbone) -> Prepared:
    path = CACHE_DIR / f"{object_id}.npz"
    if not path.exists():
        image = np.asarray(load_painting(object_id))
        ready = prepare(backbone(), image, np.zeros(image.shape[:2], np.uint8))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, image=ready.image, labels=ready.labels, features=ready.features)
    with np.load(path) as saved:
        return Prepared(**saved)


def score_at(scores: np.ndarray, spot: Spot, full_size: tuple[int, int]) -> float:
    """The highest score within REACH of the mark. `full_size` is the painting's width, height."""
    scale_x, scale_y = scores.shape[1] / full_size[0], scores.shape[0] / full_size[1]
    left, right = ((spot.spot_x + d * REACH) * scale_x for d in (-1, 1))
    top, bottom = ((spot.spot_y + d * REACH) * scale_y for d in (-1, 1))
    window = scores[max(0, int(top)) : int(bottom) + 1, max(0, int(left)) : int(right) + 1]
    return float(window.max())


def dot_contrast(image: np.ndarray, spot: Spot) -> float:
    """How much the mark stands out from what is around it: the simple rival to beat."""
    area = image[max(0, spot.y) : spot.y + spot.size, max(0, spot.x) : spot.x + spot.size]
    lightness = cv2.cvtColor(area, cv2.COLOR_RGB2LAB)[..., 0]
    lightness = cv2.GaussianBlur(lightness, (0, 0), 0.8)
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    contrast = np.maximum(
        cv2.morphologyEx(lightness, cv2.MORPH_TOPHAT, brush),
        cv2.morphologyEx(lightness, cv2.MORPH_BLACKHAT, brush),
    )
    middle = spot.size // 2
    near = contrast[middle - REACH : middle + REACH + 1, middle - REACH : middle + REACH + 1]
    return float(near.max()) / 255


def asked_once() -> list[Spot]:
    return [s for s in read_spots()[0] if not s.id.endswith("-again")]


def speck_model_scores() -> dict[str, dict[str, float]]:
    """Every mark's score from the speck model, averaged over its training runs."""
    models = []
    for path in sorted(SPECK_RUN_DIR.glob("seed*.pt")):
        model = SpeckNet()
        model.load_state_dict(torch.load(path))
        models.append(model.eval())
    scores = {}
    for spot in asked_once():
        image = np.asarray(load_crop(spot))
        middle = np.s_[spot.size // 2 - REACH : spot.size // 2 + REACH + 1]
        chances = [find_specks(m, image)[middle, middle].max() for m in models]
        scores[spot.id] = {"speck_model": float(np.mean(chances))}
    return scores


def detector_scores(run: str, network: str) -> dict[str, dict[str, float]]:
    """Every mark's score, averaged over the models trained on different folds."""
    models = []
    for path in sorted((RUNS_DIR / run).glob("fold*.pt")):
        model = NETWORKS[network]()
        model.load_state_dict(torch.load(path))
        models.append(model.eval())
    loaded = []

    def backbone():
        if not loaded:
            loaded.append(load_model())
        return loaded[0]

    spots = asked_once()
    scores = {}
    for object_id in dict.fromkeys(s.object_id for s in spots):
        ready = prepared_painting(object_id, backbone)
        maps = [predict(model, ready) for model in models]
        painting = np.asarray(load_painting(object_id))
        full_size = painting.shape[1::-1]
        for spot in (s for s in spots if s.object_id == object_id):
            scores[spot.id] = {
                o: float(np.mean([score_at(m[o], spot, full_size) for m in maps])) for o in OUTPUTS
            }
            scores[spot.id]["dot_contrast"] = dot_contrast(painting, spot)
    return scores


def ranking(scores: np.ndarray, is_speck: np.ndarray) -> float:
    """How often a speck scores higher than a look-alike: 1 is perfect, 0.5 is chance."""
    specks, others = scores[is_speck], scores[~is_speck]
    if not len(specks) or not len(others):
        return float("nan")
    ahead = specks[:, None] - others
    return float(((ahead > 0) + 0.5 * (ahead == 0)).mean())


def grade(
    scores: dict[str, dict[str, float]], answers: dict[str, str], samples: int = 2000
) -> dict:
    """Ranking of every score, with a 95% range from redrawing whole paintings."""
    ids = [i for i in scores if answers.get(i) in ("speck", "not")]
    is_speck = np.array([answers[i] == "speck" for i in ids])
    painting = np.array([i.rsplit("-", 1)[0] for i in ids])
    members = [np.flatnonzero(painting == p) for p in np.unique(painting)]
    rng = np.random.default_rng(0)
    draws = [
        np.concatenate([members[n] for n in rng.integers(len(members), size=len(members))])
        for _ in range(samples)
    ]
    result = {
        "specks": int(is_speck.sum()),
        "look_alikes": int((~is_speck).sum()),
        "unsure": sum(answers.get(i) == "unsure" for i in scores),
        "ranking": {},
    }
    for name in next(iter(scores.values())):
        values = np.array([scores[i][name] for i in ids])
        low, high = np.nanpercentile([ranking(values[d], is_speck[d]) for d in draws], [2.5, 97.5])
        result["ranking"][name] = [ranking(values, is_speck), float(low), float(high)]
    return result


def agreement(answers: dict[str, str]) -> tuple[int, int]:
    """How many of the marks asked twice got the same answer."""
    pairs = [(answers.get(i.removesuffix("-again")), a) for i, a in answers.items() if "again" in i]
    return sum(a == b for a, b in pairs), len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade a detector on specks")
    parser.add_argument("run", help="run folder, such as detail_net")
    parser.add_argument("--network", choices=NETWORKS, help="if the run has another name")
    args = parser.parse_args()
    if args.run == SPECK_RUN_DIR.name:
        scores = speck_model_scores()
    else:
        scores = detector_scores(args.run, args.network or args.run)
    answers = read_answers()
    result = grade(scores, answers)
    same, asked = agreement(answers)
    result["same_answer_when_asked_twice"] = [same, asked]
    print(json.dumps(result, indent=2))
    result["scores"] = scores
    path = RESULTS_DIR / f"specks_{args.run}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
