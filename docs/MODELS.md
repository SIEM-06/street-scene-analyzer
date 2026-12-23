# Models

No model file is committed to this repository. `python scripts/download_models.py`
(or `street-scene models`) downloads them into `models/` and refuses any file whose
SHA-256 differs from the value recorded in `src/street_scene/models.py`. A test checks
that this page and the code agree.

| Key | File | What it is | Size | Licence |
|---|---|---|---|---|
| `face` | `yunet_n_dynamic.onnx` | YuNet-n face detector, dynamic input shape (trained on WIDER FACE) | 0.3 MB | [BSD-3-Clause](https://github.com/ShiqiYu/libfacedetection.train/blob/3e238d4f3653cfcc0e17ec8f744146a845967a00/LICENSE) |
| `objects` | `yolox_l.onnx` | YOLOX-l object detector, 640x640, 80 COCO classes (default) | 216.7 MB | [Apache-2.0](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE) |
| `objects_fast` | `yolox_s.onnx` | YOLOX-s object detector, 640x640, 80 COCO classes (optional, `--fast`) | 35.9 MB | [Apache-2.0](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE) |

### `yunet_n_dynamic.onnx`

- Source: <https://raw.githubusercontent.com/ShiqiYu/libfacedetection.train/3e238d4f3653cfcc0e17ec8f744146a845967a00/onnx/yunet_n_dynamic.onnx>
- Licence: BSD-3-Clause (<https://github.com/ShiqiYu/libfacedetection.train/blob/3e238d4f3653cfcc0e17ec8f744146a845967a00/LICENSE>)
- SHA-256: `104ee26c71d5c270ce79a6b3dced91c91013260d29a6bf18f9296c5b8c4c2b12`

### `yolox_l.onnx`

- Source: <https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.onnx>
- Licence: Apache-2.0 (<https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE>)
- SHA-256: `7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411`

### `yolox_s.onnx`

- Source: <https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx>
- Licence: Apache-2.0 (<https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE>)
- SHA-256: `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063`

## Why these models

The repository is MIT-licensed, so every component it depends on has to be permissive.

| Need | Chosen | Licence | Rejected alternative and why |
|---|---|---|---|
| Face detection | YuNet-n, decoded by hand on ONNX Runtime | BSD-3-Clause (weights, training repo) | The copy in the OpenCV Model Zoo is MIT-licensed but stored in Git LFS, which is not reachable from every network (it was blocked where this project was built). The file used here comes from the author's own training repository, pinned to a commit. |
| Object detection | YOLOX-l (and YOLOX-s for `--fast`) ONNX from the official GitHub release | Apache-2.0 | Ultralytics YOLO11 is AGPL-3.0, which would force this repository to be AGPL too. torchvision detectors are BSD but pull in PyTorch for a CPU-only tool. |
| OCR | Tesseract 5 with the `tur` and `eng` language packs, through `pytesseract` | Apache-2.0 (engine, tessdata, wrapper) | EasyOCR is Apache-2.0 but needs PyTorch; RapidOCR's bundled recogniser has no Turkish character set. |
| Runtime | ONNX Runtime (MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause) | permissive | |
| Scene composition | A colour/position heuristic written for this project | MIT | SegFormer checkpoints are released under NVIDIA's research licence (non-commercial), so they are only used in the optional Colab notebook, not in the product. |

Tesseract is a system package, not a download made by this project:
`apt-get install tesseract-ocr tesseract-ocr-tur` (the Dockerfile does this).

## Training data of the models (what they have seen)

- YuNet: WIDER FACE (faces only; the model outputs boxes and five landmarks, the landmarks are discarded here).
- YOLOX-l and YOLOX-s: COCO train2017, 80 classes.
- Tesseract `tur`/`eng`: synthetic text lines rendered by the Tesseract project.

Nothing in this project was trained or fine-tuned by me; all three are used as released.
