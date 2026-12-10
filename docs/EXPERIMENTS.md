# Experiments and selection

All values describe existing frozen plate crops. Reference errors and actual identity overlap are known. Model files are public; original images and labels are privately supplied.

| Approach | Exact match | CER | Evidence |
| --- | ---: | ---: | --- |
| Scratch CRNN | 7/987 = 0.71% | 35.28% | Historical pilot, not a fourth ONNX model |
| CCT-XS pretrained | 523/987 = 52.99% | 13.72% | Published original model |
| CCT-S pretrained | 378/987 = 38.30% | 20.90% | Published original larger model |
| CCT-XS adapted | 968/987 = 98.07% | 0.44% | Published selected checkpoint |

Adapted XS reads 445 more complete strings than pretrained XS. S was not equally fine-tuned, so this is not an equal-training architecture study. No controlled training-set-size V1/V2 experiment is claimed.

Fine-tuning completed 40 epochs, selecting epoch 37 using validation exact match, CER and macro plate accuracy. Validation changed from 464/790 = 58.73% before adaptation to 779/790 = 98.61%. CCT uses positional cross-entropy; the earlier CRNN uses CTC.

Exact match includes all 987 images regardless of accept/review. Adapted CER is 35 edits / 7,896 reference characters. Accepted precision is 962/977 = 98.46%, coverage 977/987 = 98.99%, false accepts 15, abstentions 10.

There are 94 distinct declared texts in the full test. A visual audit covered 14 mismatches in the 945-crop team test: six model errors, six wrong labels, two ambiguous crops. It did not audit all 19 full-test mismatches. Frozen scores were not improved by changing inspected test references.

A fresh holdout with independently reviewed new plate groups/dates is needed. Detector misses, tracking, direction, duplicate fusion and counts require passage-level evaluation. See experiment_results.json for aggregate values without per-image records.
