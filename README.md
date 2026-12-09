# AIPARKLOG OCR Demo

A small, standalone license-plate OCR demonstration and evaluation toolkit. It runs FastPlateOCR CCT v2 ONNX models locally on plate crops and reports exact whole-plate match and character error rate on a supplied CSV dataset.

This repository contains the public demonstration code. Camera endpoints, credentials, parking records, real parking photographs, student identifiers, the private dataset and adapted model weights are excluded. It does not connect to the deployed parking installation.

## Setup

Use Python 3.11 or 3.12 in a separate virtual environment:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_model.py --model xs
```

The downloader obtains the original public model from the upstream release and verifies a pinned SHA-256. Model files remain local and are ignored by Git.

## Recognize a plate crop

```bash
python ocr.py --model models/cct_xs_v2_global.onnx --image /path/to/plate_crop.jpg
```

The input must already be a crop of a license plate. The output includes the predicted text and model confidence. Confidence is not an empirical accuracy percentage.

To try the larger pretrained S variant:

```bash
python download_model.py --model s
python ocr.py --model models/cct_s_v2_global.onnx --image /path/to/plate_crop.jpg
```

No training takes place in these commands. Selecting a larger model does not establish better performance on a particular camera or dataset.

## Evaluate your own labeled data

Create a CSV with these two columns. Each image path is relative to the dataset directory:

```csv
image_path,plate_text
images/example_001.jpg,REFERENCE_TEXT
```

The example is a schema illustration, not a real evaluation sample. Use your own images and verified labels.

```bash
python evaluate.py --model models/cct_xs_v2_global.onnx --dataset /path/to/dataset --annotations /path/to/dataset/annotations.csv --output results/run_001
```

The output directory must not already exist. The evaluator writes:

- `metrics.json`: dataset/model identities, software environment and aggregate metrics
- `predictions.csv`: expected and predicted text for every crop

It evaluates every CSV record and rejects missing, invalid or out-of-directory image paths. It does not silently drop difficult examples.

## Metric definitions

| Metric | Definition |
| --- | --- |
| Exact match | Correct complete strings divided by all evaluated crops |
| CER | Character edit distance divided by reference characters |

Use the same images, labels and preprocessing to compare models. Select checkpoints using validation data. Keep new plate identities out of training and reserve a fresh independently reviewed holdout for a generalization claim. Review duplicated identities, labeling errors and repeated frames across splits.

These metrics do not measure detector misses, tracking, direction of travel or parking occupancy. Private experimental results and their limitations are documented separately in the course-defense evidence, not redistributed here.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Implementation and reuse

The adapter uses RGB uint8 images resized to 128 x 64 pixels, the `plate` output and the upstream 37-character alphabet with 10 character slots. It expects compatible FastPlateOCR CCT v2 models. It retains the model's internal rescaling and probability output.

Pretrained architectures and weights: [FastPlateOCR](https://github.com/ankandrew/fast-plate-ocr), MIT license. See `THIRD_PARTY_NOTICES.md` and `LICENSE.FastPlateOCR.txt`. Original model weights are downloaded separately and remain under their upstream terms.

ChatGPT assisted implementation and documentation. This repository does not claim original authorship of the pretrained architecture.

## Browser demonstration and training source

The course browser application, reproducible evaluator and historical CCT/CRNN training source are now available in [course_demo](course_demo/README.md). The README explains local startup using the separately supplied private academic assets. Real plate data, adapted weights and student identifiers remain excluded from GitHub. The generic CLI above remains available with downloaded upstream models and your own crops.
