# Data

Nothing in this project was trained, so there is no training set. Data is used for three
things: sample images, evaluation, and synthetic test images.

## 1. Sample photos (committed, `samples/`)

Five street photos from the Open Images V7 validation set, each listed there as
CC BY 2.0. Author, source page, Open Images ID and SHA-256 are in `ATTRIBUTION.md` and
`samples/attribution.json`.

Selection procedure: from the validation images that have at least two street-object
boxes (car, bus, bicycle, traffic light, traffic sign, street light, truck, van, taxi,
motorcycle) and **no** person, face, head or licence-plate box, I looked at a random 45
and kept six in which, at full resolution, no person is identifiable and no plate is
readable. One of the six was later dropped because a fleet-number board on a municipal
truck was legible, which is too close to a plate for a privacy project, leaving five. This rule applies to every image in the repository, the README and the slides:
no photo with an identifiable person or a readable plate is committed, not even as a
"before" picture.

## 2. Evaluation subsets (downloaded, never committed)

`python scripts/download_data.py` writes everything to `data/` (git-ignored), about 300 MB.
Subsets are drawn with a fixed seed (7), so the same images are selected every time.

| Subset | Source | What is used | Licence | Used by |
|---|---|---|---|---|
| `openimages-faces` | Open Images V7 validation: `validation-annotations-bbox.csv` from `storage.googleapis.com/openimages/v5/`, images from `s3.amazonaws.com/open-images-dataset/validation/` | every image with a "Human face" box that also has a street object, plus a random 150 of the other face images; depictions (statues, posters) excluded | annotations CC BY 4.0, images listed as CC BY 2.0 | `scripts/eval_anonymise.py` |
| `openimages-plates` | same | a random 300 of the images with a "Vehicle registration plate" box | same | `scripts/eval_anonymise.py` |
| `coco-street` | COCO val2017: `annotations_trainval2017.zip` and images from `s3.amazonaws.com/images.cocodataset.org/` | a random 300 of the 952 images containing a car, bus, truck, traffic light, bicycle, motorcycle or stop sign | annotations CC BY 4.0; images under their individual Flickr licences | `scripts/eval_counting.py`, `scripts/eval_enhance.py` |

These images show real people and vehicles. They are read at evaluation time only, and the
reports contain aggregate numbers and charts without any image content.

Known limits of these benchmarks:

- Open Images faces are mostly medium and large. Only a few dozen of the scored faces are
  under 24 px tall, which is the size that matters most in street photos. WIDER FACE has
  that range but its host was not reachable from the build environment;
  `notebooks/colab_benchmarks.ipynb` runs it.
- Open Images boxes are not exhaustive for every class in every image, so the reports give
  recall and redacted area, not precision.
- COCO val2017 is held out from YOLOX's training set but is the same kind of photo. It is
  not Istanbul street imagery, and my own street photos would score lower.

## 3. Synthetic images (generated, `street_scene/synth.py`)

- **Rendered Turkish signs** for the OCR evaluation: phrases drawn with DejaVu and
  Liberation fonts on a textured wall, with three damage levels (clean; mild and hard add
  perspective, rotation, blur, exposure change, noise and JPEG compression). Ground truth
  is exact because the text is known. Half of the phrases use words from the bundled
  lexicon, half use held-out words.
- **Drawn street scenes** for tests and the composition sanity check: sky gradient,
  buildings, trees, road, box cars and stick people. "Faces" and "plates" are patches of
  random texture, which lets tests measure whether fine detail survives redaction without
  involving any real person.

## 4. The Turkish sign lexicon (`src/street_scene/data/tr_sign_lexicon.txt`)

About 330 words written by hand for this project: common sign vocabulary, Istanbul
districts and landmarks, and Turkish cities. MIT-licensed like the code. It is only used by
the optional OCR post-correction.

## The course project's photos

The original course project used 47 Istanbul street photos taken by the team. They contain
identifiable passers-by and readable plates, so they are not part of this repository and
were not used here.
