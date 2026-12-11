# AIPARKLOG · Plate OCR

[![Public OCR checks](https://github.com/Durchiks/aiparklog-v2/actions/workflows/ci.yml/badge.svg)](https://github.com/Durchiks/aiparklog-v2/actions/workflows/ci.yml)

Read a cropped plate locally and compare three saved ONNX models. This repository includes the fine-tuned XS model, two pretrained baselines, browser UI, evaluation and historical training source.

**Recorded adapted-XS result: 968/987 complete strings correct (98.07%), CER 0.44%.** These scores describe an existing frozen collection with known reference errors and actual plate-identity overlap. They are not an independent estimate for new vehicles or a complete parking installation.

[Model card](models/README.md) · [Experiments](docs/EXPERIMENTS.md) · [Architecture](docs/ARCHITECTURE.md) · [Русская инструкция](README_RU.md)

## Quick start

Use CPython 3.10-3.12, preferably 3.12 x64. Windows also needs the Microsoft Visual C++ runtime. Dependencies need an initial installation; the three model files are already included.

```bash
git clone https://github.com/Durchiks/aiparklog-v2.git
cd aiparklog-v2
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/verify_models.py
.\.venv\Scripts\python.exe app.py
```

Linux/macOS:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/verify_models.py
.venv/bin/python app.py
```

Open **http://127.0.0.1:8765**, upload your own plate crop and click **Run all three models**. The app returns new text, confidence, review decisions and latency. It binds to loopback and keeps uploads in memory. Ctrl+C stops it; use `--no-browser` or `--port 8766` if needed.

No private dataset or camera connection is required. The full 987-image verification needs the separately supplied private academic assets.

While the root `app.py` server is running, open another terminal in the repository and check it:

```bash
python scripts/check_demo_health.py
```

Use the same virtual-environment Python as the server. Expected: `DEMO_HEALTH_OK` and exit code 0. For another port use `--port 8766`. An unavailable server, invalid JSON or an unexpected API contract returns exit code 1. This checks the public upload-only server; OCR inference is checked by the tests below. It does not measure accuracy or check the original private gallery server.

See [versions and artifact identities](docs/VERSIONS.md) for the inference environment and historical training pins.

## Live cameras on an existing mini-PC

For an existing AIPARKLOG mini-PC with working cameras, a separate [live camera demo](docs/LIVE_DEMO_RU.md) reads the local CV frame bridge, detects plates and runs the pinned adapted XS model. It does not replace the production OCR model or write parking events. Start it from Windows using `scripts/Start-Live-Demo.ps1 -SshTarget user@parking-gateway`, or run `live_demo.py --project /path/to/aiparklog-2` on that mini-PC. This live path needs the installed plate detector and frame bridge; it is separate from the upload-only quick start above.

## Recorded comparison

| Model | Exact strings | Exact match | CER |
| --- | ---: | ---: | ---: |
| CCT-XS pretrained | 523/987 | 52.99% | 13.72% |
| **AIPARKLOG CCT-XS adapted** | **968/987** | **98.07%** | **0.44%** |
| CCT-S pretrained | 378/987 | 38.30% | 20.90% |

All rows use the same existing test crops. S was not equally fine-tuned; this does not isolate architecture quality. Confidence is not measured accuracy. [Aggregate data](docs/experiment_results.json) contains no per-image identities.

## Structure

| Path | Purpose |
| --- | --- |
| `app.py`, `web/` | Public upload-only local UI |
| `models/` | Three ONNX files, manifest and model card |
| `ocr.py`, `evaluate.py` | Single-image CLI and labeled-data evaluation |
| `course_demo/` | Original defense gallery, CSV audit and historical training source |
| `scripts/`, `tests/` | Model verification and executable tests |
| `docs/`, `.github/workflows/` | Architecture, reproduction and CI |

## CLI and evaluation

```bash
python ocr.py --model models/finetuned_xs.onnx --image /path/to/your_plate_crop.jpg
python evaluate.py --model models/finetuned_xs.onnx --dataset /path/to/dataset --annotations /path/to/dataset/annotations.csv --output results/run_001
python -m unittest discover -s tests -v
```

Supply your own CSV with exactly `image_path,plate_text`; paths must be relative to the dataset directory. The evaluator preserves all records, rejects invalid paths and writes model/data identities, metrics and predictions to a new output folder. Your dataset produces your score, not automatically 98.07%.

CI verifies published model hashes and real CPU inference through HTTP using a synthetic image. Synthetic tests establish execution, not recognition accuracy. Full-frame detection, tracking, direction and occupancy are outside this crop demo.

## Attribution and privacy

FastPlateOCR supplies the architecture and original weights under MIT; adapted XS is a fine-tuned derivative. Preserve [LICENSE.FastPlateOCR.txt](LICENSE.FastPlateOCR.txt) and [third-party notices](THIRD_PARTY_NOTICES.md).

The three ONNX inference files are deliberately published. Historical training source is readable, but fresh training requires additional private inputs, upstream Keras assets and training dependencies. See [reproduction](docs/REPRODUCIBILITY.md).

ChatGPT assisted implementation, review, experiment analysis and documentation. Real images, reference-label datasets, databases, camera endpoints, credentials and student identifiers remain private.
