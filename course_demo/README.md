# Course demonstration and training source
This directory publishes the exact standalone browser-demo, evaluator, CSV-audit and historical training source used for the private course defense. It adds no camera access, production services, photographs or model weights. Source files include explanatory Russian comments.

## Run the browser application shown in the defense
The adapted weights and real plate crops are private academic assets. Use the privately supplied AIPARKLOG_Defense_Short_20261209 package for a complete reproducible run. Its root Python/HTML files match the files here.

To run this source checkout with the same assets, copy the `dataset/`, `models/` and `evidence/` directories from that private package into `course_demo/`, without committing them. Create a Python 3.12 environment and install the inference dependencies:

```bash
python -m venv .venv
# Activate .venv using your operating system's command.
python -m pip install -r course_demo/requirements-demo.txt
python course_demo/demo.py
```

Open http://127.0.0.1:8765 . Select a saved test crop or upload a cropped plate image. New predictions run locally. The application loads saved ONNX files; it does not retrain. If using the private complete package, its PowerShell scripts and bundled wheels support offline setup after Python and the system runtime prerequisites are installed.

```bash
python course_demo/verify_result.py
python -m unittest discover -s course_demo/tests -v
```

`verify_result.py` reruns adapted-model inference and independently recounts the new CSV. It reports the actual measured result, including a failure if it differs from recorded evidence. `verify_package.py` belongs to the complete private package and requires its SHA256SUMS.json; copying only selected public source files is not a package-integrity verification.

## Training source
`training/original_train_local.py` and `training/export_mapped.py` are commented historical source for CCT fine-tuning and export. They require reviewed source inputs, original upstream Keras assets and training dependencies beyond inference requirements. See `training/README_EN.md`.

`training/pilot/scripts/train_course_ocr.py` is the earlier CRNN pilot trained from random weights. Its isolated dataset helper lives in `training/pilot/aiparklog/training/course_ocr.py`. It requires PyTorch, Pillow and its historical snapshot schema. The portable demonstration manifest has a different schema and cannot be substituted silently. Pilot weights and raw review inputs are not redistributed here. These are source/provenance files, not a claim of a fully bundled fresh training environment.

## Reuse and scope
FastPlateOCR supplies the CCT architecture and original weights under MIT. The project adds data review, fine-tuning integration, evaluation and the local interface. ChatGPT assisted implementation, review and documentation. Existing test labels and identity separation have known limitations. No camera-feed, detector or parking-count accuracy is established by this crop demo.

Never commit private assets, student identifiers, camera URLs, credentials or the complete defense ZIP. The repository root retains a generic public OCR CLI that works with upstream pretrained models downloaded separately and user-supplied crops.
