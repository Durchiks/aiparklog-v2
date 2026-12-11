# Third-party notices

Architecture, original weights, alphabet and preprocessing: FastPlateOCR by ankandrew and contributors, https://github.com/ankandrew/fast-plate-ocr .

License: MIT. The original copyright and permission notice are retained in LICENSE.FastPlateOCR.txt.

This repository redistributes the original CCT-XS v2, original CCT-S v2 and an AIPARKLOG fine-tuned CCT-XS derivative as ONNX inference files. Their identities, upstream origins and limits are documented in models/README.md and models/manifest.json. This does not imply original authorship of the pretrained architecture.

ONNX Runtime, NumPy and OpenCV are installed separately under their own licenses. Private images, reference-label datasets, production databases and credentials are not redistributed.

ChatGPT assisted implementation, review and documentation. Annotation included team participation and disclosed assisted owner review, rather than an independent audit of all labels.

## Live plate detector

The separate live demo uses an existing installation's `plate_detector.onnx`, pinned to SHA-256 `e5350bb2152eb44fa129b2438d1e39bbbf3c27accfe51cd893ce6e17d028d0b9`. The installation manifest identifies [faisalthaheem/open-lpr-models](https://huggingface.co/faisalthaheem/open-lpr-models/tree/aed0df35ec2891c5a90437041ebeadb592cc516b) and Apache-2.0, based on [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX). Detector weights are not redistributed in this repository or the live-demo ZIP. Letterbox preprocessing and decoded-box geometry follow the pinned export's existing AIPARKLOG contract. The adapted OCR remains the MIT-attributed FastPlateOCR derivative described above.

