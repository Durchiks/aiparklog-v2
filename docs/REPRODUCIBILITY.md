# Reproduction paths

## Public inference

The root models/ folder includes three ONNX files and pinned SHA-256 values.

```bash
python scripts/verify_models.py
python app.py
python -m unittest discover -s tests -v
```

Upload your own cropped plate. Outputs are new computations. A model hash establishes file identity, not label correctness or generalization. Test your own labeled dataset with evaluate.py; your data produces its own measured score.

## Original 987-image test

Exact reproduction needs the privately supplied academic package with frozen images, labels and evidence. The public aggregate summary alone is not the dataset.

For the original course_demo source, copy dataset/, models/ and evidence/ from the private package into course_demo/. Those folders stay ignored by Git. The root published model bytes match the private inference artifacts.

```bash
python course_demo/verify_result.py
python -m unittest discover -s course_demo/tests -v
```

verify_result.py runs new inference and independently audits the new CSV. verify_package.py requires the private complete SHA256SUMS.json and is not a check for an arbitrary partial checkout.

## Fresh training

Historical CCT training/export source is in course_demo/training/. It needs reviewed input ZIP schema, original upstream Keras assets and training dependencies. The earlier CRNN pilot requires its own snapshot schema and PyTorch dependencies.

A complete new training environment, private input archive and H5 checkpoint are not bundled. The portable inference manifest is not automatically interchangeable with original training inputs. See the training README for prerequisites.
