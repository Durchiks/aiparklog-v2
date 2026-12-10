# Published OCR model card

## AIPARKLOG CCT-XS v2 adapted

A fine-tuned derivative of the FastPlateOCR CCT-XS v2 Global model. The ONNX file contains the plate-text output and uses ONNX Runtime CPU. This is an experimental inference artifact, not a production approval.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| finetuned_xs.onnx | 3,039,516 | 4bd7e6c3424be3ee749023f65ddf76a80e8aabfdb4f1531290fb88c98f8f34c1 |
| baseline_xs.onnx | 3,344,292 | 8031afb5fdc6b4d80462c9d542f1284ebd2cfddf5dbacd62609848d7e2855f44 |
| alternative_s.onnx | 5,262,230 | 384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b |

The model bytes are identical to the evaluated defense artifacts. The loader checks the manifest SHA before loading. The H5 training checkpoint is not required for inference and is not included.

## Input and decoding

Input: a decoded BGR plate crop, linear resize to width 128 and height 64, conversion to RGB uint8 NHWC [1,64,128,3]. The graph retains internal rescaling; do not divide by 255 externally.

Output: plate probabilities [1,10,37], alphabet 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_. Argmax at each position, remove trailing underscores. This CCT decoder does not collapse repeated characters as CTC does. Confidence is the geometric mean of selected character probabilities.

## Data and training

Own AIPARKLOG parking-image archive, annotated through Telegram review and completed with disclosed assisted owner review. Full collection: 6,523 crops; team subset: 6,249. Fine-tuning used 4,514 training and 790 validation crops from the team subset.

Recorded run: 40 epochs, selected checkpoint 37, Adam 0.00001, batch 32, seed 42, positional sparse categorical cross-entropy. Validation: 779/790 = 98.61%. The earlier scratch CRNN pilot uses a different architecture and CTC loss.

## Result and limits

Adapted XS: 968/987 exact strings = 98.07%; 35 edits / 7,896 reference characters = CER 0.44%. Accepted precision 98.46%, coverage 98.99%, 15 false accepted reads against existing references.

The full test has 94 distinct declared texts, not 987 independent vehicles. Known reference errors, correlated crops and actual plate identity overlap across splits prevent a clean unseen-vehicle claim. The test has been inspected. Collect a new independently reviewed holdout before deployment claims. S was not equally fine-tuned.

This model does not detect a plate in a complete frame, track vehicles, determine direction or measure occupancy. Public synthetic HTTP tests establish execution, not OCR accuracy.

## Provenance and license

[FastPlateOCR](https://github.com/ankandrew/fast-plate-ocr), MIT. Retain [LICENSE.FastPlateOCR.txt](../LICENSE.FastPlateOCR.txt).

Original XS asset: https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_xs_v2_global.onnx

Original S asset: https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_s_v2_global.onnx

The adapted weights derive from the upstream XS model. ChatGPT assisted implementation, annotation review, experiment analysis and documentation. Raw images and reference labels remain private.
