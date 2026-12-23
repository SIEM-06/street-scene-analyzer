# Attribution

## Sample photographs (`samples/`)

The five photographs in `samples/` come from the Open Images V7 validation set. Open Images
lists each of them under the Creative Commons Attribution 2.0 licence
(<https://creativecommons.org/licenses/by/2.0/>) and records the author and the original
Flickr page below. They were chosen because they contain no identifiable people and no
readable licence plates, and are redistributed byte-for-byte as served by Open Images
(its 1024-pixel copies of the Flickr originals). The MIT licence of this repository does **not** apply to them.

| File | Title | Author | Source | Licence |
|---|---|---|---|---|
| `samples/street_sign_hillside.jpg` | "Laguna" | Tyler-Adams | <https://www.flickr.com/photos/tye554/5608333084> | CC BY 2.0 |
| `samples/avenue_traffic.jpg` | "100_0220r" | Daniel Oines | <https://www.flickr.com/photos/dno1967b/20685438985> | CC BY 2.0 |
| `samples/rural_road_truck.jpg` | "Fire trucks racing South on Kanan road." | IvyMike | <https://www.flickr.com/photos/ivymike/48421176> | CC BY 2.0 |
| `samples/signal_and_sign.jpg` | "IMG_0548" | JamesZ_Flickr | <https://www.flickr.com/photos/jamesz_flickr/4341215320> | CC BY 2.0 |
| `samples/bicycle_signal.jpg` | "IMG_3301" | pravin.premkumar | <https://www.flickr.com/photos/pravin8/5026521433> | CC BY 2.0 |

Open Images IDs, author profile links and SHA-256 checksums are in
`samples/attribution.json`. Open Images states that it tried to identify images licensed
under CC BY 2.0 but makes no warranty about the licence status of any image; if you are an
author and want a photo removed, open an issue.

Images derived from these photos in `reports/` and `docs/slides/` (annotated outputs,
synthetically degraded versions) are adaptations under the same CC BY 2.0 terms.

## Models (downloaded, never committed)

| Model | Authors | Licence |
|---|---|---|
| YuNet face detector | Shiqi Yu and contributors, <https://github.com/ShiqiYu/libfacedetection.train> | BSD-3-Clause |
| YOLOX-l, YOLOX-s | Megvii Inc., <https://github.com/Megvii-BaseDetection/YOLOX> | Apache-2.0 |
| Tesseract OCR and `tur`/`eng` data | The Tesseract authors, <https://github.com/tesseract-ocr> | Apache-2.0 |

## Evaluation data (downloaded at evaluation time, never committed)

- Open Images V7 (annotations CC BY 4.0, images listed as CC BY 2.0), Google LLC.
- COCO 2017 (annotations CC BY 4.0; images under their individual Flickr licences), COCO Consortium.

See `docs/DATA.md` and `docs/MODELS.md` for URLs and checksums.
