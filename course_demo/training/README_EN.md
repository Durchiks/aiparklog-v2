# Historical training and export provenance
These are readable commented copies of the scripts used in the recorded experiment, not the default presentation entry point.

original_train_local.py expects the original reviewed ZIP with source_manifest.json and review.json, upstream assets/cct_xs_v2_global.keras, its YAML and asset hashes, and CUDA/training dependencies. The exact original reviewed source ZIP and upstream Keras asset set are not fully included here. The private academic package contains frozen image splits, portable manifests, selected .h5 weights, exported ONNX, metrics and history. This public checkout contains the three ONNX inference models and aggregate metrics; private inputs and H5 training weights are not redistributed.

The default historical deadline was 09:30 Asia/Tashkent. A new training invocation requires an explicit future --finish-by including timezone. --smoke is a small CPU plumbing check and cannot support a quality claim. original_requirements.txt is a historical list and is not a complete CUDA/training lock; installing inference wheels does not create the training environment.

export_mapped.py expects the historical input/metrics.json, input/best.weights.h5, upstream ONNX and upstream Keras layout. It maps tensor identities, checks coverage, extracts plate and requires separate output parity validation. The recorded validation and mapping are retained in the private evidence package. Do not run the historical path assumptions unchanged and describe a failed run as successful.

For public inference, use the root app.py or ocr.py with the published ONNX files. The original defense gallery and full evaluation require private academic assets. Explanatory comments do not change Python AST. The original fixed experiment and all known label limitations remain explicit.
