# Models

No model file is committed to this repository. `python scripts/download_models.py`
(or `street-scene models`) downloads them into `models/` and refuses any file whose
SHA-256 differs from the value recorded in `src/street_scene/models.py`. A test checks
that this page and the code agree.

| Key | File | What it is | Size | Licence |
|---|---|---|---|---|
| `face` | `yunet_n_dynamic.onnx` | YuNet-n face detector, dynamic input shape (trained on WIDER FACE) | 0.3 MB | [BSD-3-Clause](https://github.com/ShiqiYu/libfacedetection.train/blob/3e238d4f3653cfcc0e17ec8f744146a845967a00/LICENSE) |
| `objects` | `dfine_l_obj365_e25.pth` | D-FINE-L object detector, 640x640, 365 Objects365 classes (default) | 128.4 MB | [Apache-2.0](https://github.com/Peterande/D-FINE/blob/master/LICENSE), see the note below |
| `objects_fast` | `dfine_s_obj365.pth` | D-FINE-S object detector, 640x640, 365 Objects365 classes (optional, `--fast`) | 43.3 MB | [Apache-2.0](https://github.com/Peterande/D-FINE/blob/master/LICENSE), see the note below |

**Before commercial use:** the D-FINE code and checkpoints are published under Apache-2.0, but the authors warn that checkpoints trained on Objects365 "may be subject to the Objects365 dataset terms and should not be assumed to be commercially cleared". This is a portfolio project; anyone who wants to sell something built on it has to settle that question first.

### `yunet_n_dynamic.onnx`

- Source: <https://raw.githubusercontent.com/ShiqiYu/libfacedetection.train/3e238d4f3653cfcc0e17ec8f744146a845967a00/onnx/yunet_n_dynamic.onnx>
- Licence: BSD-3-Clause (<https://github.com/ShiqiYu/libfacedetection.train/blob/3e238d4f3653cfcc0e17ec8f744146a845967a00/LICENSE>)
- SHA-256: `104ee26c71d5c270ce79a6b3dced91c91013260d29a6bf18f9296c5b8c4c2b12`

### `dfine_l_obj365_e25.pth`

- Source: <https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_l_obj365_e25.pth>
- Licence: Apache-2.0 (<https://github.com/Peterande/D-FINE/blob/master/LICENSE>), trained on Objects365
- SHA-256: `af2ec45453ce9dfb3208f852ae199adfd8fe232c458016b4bcb27bced23a69db`

### `dfine_s_obj365.pth`

- Source: <https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_s_obj365.pth>
- Licence: Apache-2.0 (<https://github.com/Peterande/D-FINE/blob/master/LICENSE>), trained on Objects365
- SHA-256: `b96e35e5aef3dfe4853b76efa7ac8d02179fedcf60f6f3cfb0e69b29399b71a2`

### How a PyTorch checkpoint runs without PyTorch

The authors publish `.pth` files, not ONNX. A `.pth` is an uncompressed zip, so every weight is a plain byte range in it, and ONNX can read weights from byte ranges of another file. This package ships only the graph (about 0.1 MB, `src/street_scene/data/*.onnx.gz`), whose tensors point into the official download. The checksum above is therefore the checksum of the authors' own file, and nobody has to trust a copy converted by me. `scripts/export_dfine_graph.py` rebuilds the graphs; its output differs from PyTorch by less than 0.00001.

## Why these models

The repository is MIT-licensed, so every component it depends on has to be permissive. The Objects365 note above is the one open question.

| Need | Chosen | Licence | Rejected alternative and why |
|---|---|---|---|
| Face detection | YuNet-n, decoded by hand on ONNX Runtime | BSD-3-Clause (weights, training repo) | The copy in the OpenCV Model Zoo is MIT-licensed but stored in Git LFS, which is not reachable from every network (it was blocked where this project was built). The file used here comes from the author's own training repository, pinned to a commit. |
| Object detection | D-FINE-L (and D-FINE-S for `--fast`), official checkpoints | Apache-2.0 | YOLOX-l (Apache-2.0, v0.2 of this project) knows only the 80 COCO classes: no minibus, street light, traffic sign in general, bin or awning. Ultralytics YOLO is AGPL-3.0, which would force this repository to be AGPL too. |
| OCR | Tesseract 5 with the `tur` and `eng` language packs, through `pytesseract` | Apache-2.0 (engine, tessdata, wrapper) | EasyOCR is Apache-2.0 but needs PyTorch; RapidOCR's bundled recogniser has no Turkish character set. |
| Runtime | ONNX Runtime (MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause) | permissive | |
| Scene composition | A colour/position heuristic written for this project | MIT | SegFormer checkpoints are released under NVIDIA's research licence (non-commercial), so they are only used in the optional Colab notebook, not in the product. |

Tesseract is a system package, not a download made by this project:
`apt-get install tesseract-ocr tesseract-ocr-tur` (the Dockerfile does this).

## Training data of the models (what they have seen)

- YuNet: WIDER FACE (faces only; the model outputs boxes and five landmarks, the landmarks are discarded here).
- D-FINE-L and D-FINE-S: Objects365, 365 classes, of which this project uses 33 grouped into 24 street labels.
- Tesseract `tur`/`eng`: synthetic text lines rendered by the Tesseract project.

Nothing in this project was trained or fine-tuned by me; all three are used as released.
