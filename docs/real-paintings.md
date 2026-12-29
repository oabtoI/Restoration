# Test on real damaged paintings

Most of our other tests use made-up damage. This one runs the whole app on photos of 20 paintings with real
damage, and a person can look at every result.

**Never train on these paintings.** They are listed in
[splits/real_damage.json](../splits/real_damage.json) with their source and licence. Ten are from The Met and
ten from the Smithsonian American Art Museum, all in the public domain (CC0). None are in ARTeFACT, which the
detector learned from, or in any of our other lists.

## Result

Version tested: `1aa049c`, the before-and-after app with pull requests 9 and 10.

| Rating | Paintings |
| --- | --- |
| Would keep | 8 |
| Needs work | 9 |
| Worse than before | 3 |

Claude rated all 20 by eye. Arianna then checked 12 of them and lowered two, *Our Lady of Guadalupe* and *Portrait of
a Youth*, because painted design was lost. The other 8 are still Claude's view. No conservator has checked them. Both
settings were run, and the better one was rated. That was Careful on 19 of the 20.

## What goes wrong, worst first

| Problem | Careful | Thorough |
| --- | --- | --- |
| Erases painted detail, such as a lance, a gold wreath or a face | 5 | 11 |
| Fills big holes with a blurry smudge | 6 | 10 |
| Spills past the painting's edge into the wall or frame | 2 | 9 |
| Misses worn or hazy paint | 4 | 1 |
| Leaves fine cracks and specks behind | 12 | 1 |

The numbers are paintings out of 20.

Arianna's notes point to the same two problems. The app paints over things the artist meant to be there, such as a
border pattern, white strokes on a hill, or the light in an eye. And it finds too little: worn skirts, stained
faces and cracks are left behind. Part of what is left on faces comes from this test, which turns down marks on
healthy faces. On *Portrait of the Artist* that was 102 of the 104 marks on the face.

## All 20

| Painting | Rating | Setting | Problems |
| --- | --- | --- | --- |
| [Dr. Ancus Marcius Hoffar](https://americanart.si.edu/collections/search/artwork/?id=24764) | Would keep | Careful | leaves damage behind |
| [Portrait of a Boy](https://americanart.si.edu/collections/search/artwork/?id=27015) | Would keep | Careful | leaves damage behind |
| [Portrait of a Man](https://americanart.si.edu/collections/search/artwork/?id=25096) | Would keep | Careful | leaves damage behind |
| [Portrait of the Artist, Age 23](https://americanart.si.edu/collections/search/artwork/?id=16343) | Needs work | Careful | misses worn or hazy paint |
| [Edward Meyer Kern?](https://americanart.si.edu/collections/search/artwork/?id=25051) | Would keep | Thorough | none |
| [Aúh-ka-nah-paw-wáh, Earth Standing, an Old and Valiant Warrior](https://americanart.si.edu/collections/search/artwork/?id=4046) | Needs work | Careful | misses worn or hazy paint |
| [Walter Shirlaw](https://americanart.si.edu/collections/search/artwork/?id=7655) | Would keep | Careful | leaves damage behind |
| [The Stable](https://americanart.si.edu/collections/search/artwork/?id=114097) | Would keep | Careful | none |
| [St. Anthony with the Christ Child](https://americanart.si.edu/collections/search/artwork/?id=633) | Worse than before | Careful | erases painted detail, blurry fill |
| [Nuestra Señora de los Desamparados (Our Lady of the Forsaken)](https://www.metmuseum.org/art/collection/search/236111) | Needs work | Careful | leaves damage behind, misses worn or hazy paint |
| [Saint Lucy](https://www.metmuseum.org/art/collection/search/232204) | Needs work | Careful | leaves damage behind, blurry fill, spills past the edge |
| [Moonlight Marine](https://www.metmuseum.org/art/collection/search/11979) | Would keep | Careful | leaves damage behind |
| [The Presentation in the Temple](https://www.metmuseum.org/art/collection/search/435828) | Needs work | Careful | blurry fill |
| [Saint Louis of Toulouse](https://www.metmuseum.org/art/collection/search/437850) | Would keep | Careful | blurry fill |
| [Our Lady of Guadalupe](https://americanart.si.edu/collections/search/artwork/?id=8646) | Worse than before | Careful | erases painted detail |
| [Saint George](https://www.metmuseum.org/art/collection/search/437558) | Worse than before | Careful | erases painted detail |
| [The Archangel Raphael and Tobias](https://www.metmuseum.org/art/collection/search/459014) | Needs work | Careful | leaves damage behind, misses worn or hazy paint |
| [The Entombment](https://www.metmuseum.org/art/collection/search/459022) | Needs work | Careful | leaves damage behind, blurry fill, spills past the edge |
| [Portrait of a Youth with a Surgical Cut in one Eye](https://www.metmuseum.org/art/collection/search/547768) | Needs work | Careful | leaves damage behind, erases painted detail |
| [Portrait of an elderly lady with a gold wreath](https://www.metmuseum.org/art/collection/search/547859) | Needs work | Careful | erases painted detail, blurry fill, leaves damage behind |

The reasons are in [results/real_damage_ratings.json](../results/real_damage_ratings.json).

## How marks were approved

In the app a person approves each mark. Here a fixed rule stands in for them, so that two versions can be
compared fairly: approve every mark, except those lying mostly in a zone listed under `leave`. The zones cover
healthy faces, some painted details, and the wall or frame around a painting. They were drawn by hand after
looking at what the app had marked. Nothing is brushed in, and the varnish slider stays at zero.

## Run it on a new version

```bash
python -m restoration.real_damage.run --name my-version
python -m restoration.real_damage.run --name my-version --only george anthony    # just a few
```

It downloads the photos the first time, about 130 MB. All 20 take about an hour and a half on four processor
cores. Each painting gets a folder in `outputs/real_damage/my-version/`, and its `sheet.jpg` shows before,
Careful and Thorough side by side.

## Limits

- 20 paintings chosen because their damage is easy to see. The totals are a guide, not a precise score.
- Approving everything without looking would do worse than this, because the zones protect most faces.
- Ratings by eye can shift from day to day. Compare new versions side by side, not only by their totals.
