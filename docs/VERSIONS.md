# Versions and artifact identities

Snapshot documented on 11 December 2026. This date labels the documentation; it is not an invented software release version. Use a Git commit SHA to identify source precisely.

## Public inference

| Component | Recorded or checked version |
| --- | --- |
| CPython | CI targets 3.10 and 3.12; Windows defense run used 3.12 x64 |
| NumPy | 2.2.6 |
| opencv-python-headless | 4.12.0.88; `cv2.__version__` reports 4.12.0 |
| ONNX Runtime | 1.23.2, CPU inference |
| Upstream model families | FastPlateOCR CCT-XS v2 and CCT-S v2 |
| Adapted artifact | AIPARKLOG fine-tuned CCT-XS v2, selected epoch 37 of 40 |

`requirements.txt` is the public inference lock. The original Windows offline package has a separate full dependency lock and local wheels. Historical `course_demo/training/original_requirements.txt` records Keras 3.13.2, fast-plate-ocr 1.1.0, ONNX Runtime 1.23.2, pydantic 2.12.4, NumPy 2.2.6 and Pillow 11.3.0. That list is not a complete reproducible training environment: backend, device libraries, private input archives and upstream Keras assets are also required.

## Published model files

| File | SHA-256 |
| --- | --- |
| `models/baseline_xs.onnx` | 8031afb5fdc6b4d80462c9d542f1284ebd2cfddf5dbacd62609848d7e2855f44 |
| `models/finetuned_xs.onnx` | 4bd7e6c3424be3ee749023f65ddf76a80e8aabfdb4f1531290fb88c98f8f34c1 |
| `models/alternative_s.onnx` | 384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b |

Run `python scripts/verify_models.py` to verify all three files. See `models/manifest.json` for input/output contracts and `THIRD_PARTY_NOTICES.md` for sources and licenses. Hashes identify bytes; they do not establish recognition accuracy.

## Scope of evidence

The recorded 98.07% is 968/987 exact strings on the existing frozen collection. Full verification requires the private academic dataset and labels. Public tests use a synthetic image to check real inference without publishing photographs. The health CLI checks server availability and the expected upload-only API contract. Neither check re-measures the private dataset's accuracy.
