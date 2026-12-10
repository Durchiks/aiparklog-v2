# Public application architecture

The public adapter reuses the defense model loader, decoding, acceptance rule and HTTP validation, while replacing the private gallery with image upload.

```mermaid
flowchart TD
    U["Browser plate crop"] --> H["app.py: local HTTP"]
    H --> V["Host, token, size and image checks"]
    V --> M["Recognizers: checked ONNX sessions"]
    M --> D["RGB input, inference, decoding"]
    D --> R["JSON: text, confidence, latency"]
    R --> U
    A["Recorded aggregate metrics"] --> U
```

| Component | Responsibility |
| --- | --- |
| app.PublicDemo | Root models and aggregate metrics; no private dataset |
| app.public_handler | Public HTML, reusing existing request validation |
| course_demo.demo.make_handler | Host/token validation, 8 MiB limit, image decode and response |
| course_demo.compare_models.Recognizers | SHA check, CPU sessions and three-model calls |
| course_demo.project_ocr.recognize_plate | RGB input, ONNX plate output, slot decoding and confidence |
| eligible_ocr_vote | Format and overall/minimum confidence thresholds |
| web/index.html | Local preview and escaped result rendering |

An upload performs inference, never training. Calls are serialized by a lock. Uploads stay in memory. No arbitrary file-serving endpoint is exposed. The server binds only to 127.0.0.1 and is a local demo, not a hardened public internet service.

Aggregate data in docs/experiment_results.json is recorded evidence, separate from new per-image inference. An unlabeled upload cannot establish accuracy. The original private course gallery retains its prerequisites. Nothing connects this public app to production cameras or changes the installed parking system.
