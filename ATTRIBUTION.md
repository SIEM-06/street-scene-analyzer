# Attribution

## Sample photographs (`samples/`)

The six photographs in `samples/` were taken in Turkey and come from Open Images V7. Open Images
lists each of them under the Creative Commons Attribution 2.0 licence
(<https://creativecommons.org/licenses/by/2.0/>) and records the author and the original
Flickr page below. They were chosen because they contain no identifiable people and no
readable licence plates. Five are redistributed byte-for-byte as served by Open Images (its 1024-pixel
copies of the Flickr originals); `aqueduct_traffic.jpg` was **cropped** at the right edge, where a
person sat. The MIT licence of this repository does **not** apply to them.

| File | Title | Author | Source | Licence |
|---|---|---|---|---|
| `samples/sunset_avenue.jpg` | "Turkey : Istanbul" | Maya-Anaïs Yataghène | <https://www.flickr.com/photos/mayanais/16142842024> | CC BY 2.0 |
| `samples/aqueduct_traffic.jpg` | "Istanbul" | Jerome Bon | <https://www.flickr.com/photos/girolame/419941544> | CC BY 2.0 |
| `samples/highway_signs.jpg` | "Konya yolu" | Onur Demirsoy | <https://www.flickr.com/photos/onurdemirsoy/5253684929> | CC BY 2.0 |
| `samples/coastal_highway.jpg` | "Dedicated Bus Lanes - East of Istanbul" | paulsupawanich | <https://www.flickr.com/photos/supawanich/7329099662> | CC BY 2.0 |
| `samples/hill_street.jpg` | "Istanbul" | Jerome Bon | <https://www.flickr.com/photos/girolame/419939546> | CC BY 2.0 |
| `samples/country_road_sign.jpg` | "Siverek, Turkey 2009-11-06" | Minamie's Photo | <https://www.flickr.com/photos/minamie/4080841134> | CC BY 2.0 |

Open Images IDs, author profile links and SHA-256 checksums are in
`samples/attribution.json`. Open Images states that it tried to identify images licensed
under CC BY 2.0 but makes no warranty about the licence status of any image; if you are an
author and want a photo removed, open an issue.

Images derived from these photos in `reports/` and `docs/slides/` (annotated outputs,
synthetically degraded versions) are adaptations under the same CC BY 2.0 terms.

## Models (downloaded, never committed)

The two files `src/street_scene/data/dfine_*.onnx.gz` describe the structure of the D-FINE network and
contain almost none of its weights. They were exported from the D-FINE code (Apache-2.0).

| Model | Authors | Licence |
|---|---|---|
| YuNet face detector | Shiqi Yu and contributors, <https://github.com/ShiqiYu/libfacedetection.train> | BSD-3-Clause |
| D-FINE-L, D-FINE-S | Yansong Peng and contributors, <https://github.com/Peterande/D-FINE> | Apache-2.0; trained on Objects365, see `docs/MODELS.md` |
| Tesseract OCR and `tur`/`eng` data | The Tesseract authors, <https://github.com/tesseract-ocr> | Apache-2.0 |

## Evaluation data (downloaded at evaluation time, never committed)

- Open Images V7 (annotations CC BY 4.0, images listed as CC BY 2.0), Google LLC.
- COCO 2017 (annotations CC BY 4.0; images under their individual Flickr licences), COCO Consortium.

See `docs/DATA.md` and `docs/MODELS.md` for URLs and checksums.
