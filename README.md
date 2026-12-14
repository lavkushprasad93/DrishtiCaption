# Image Captioning with Attention

A lightweight browser demo for the ResNet50 encoder, Bahdanau attention, and GRU decoder. Inference uses ONNX Runtime on the CPU; TensorFlow is not used.

## Setup

1. Use Python 3.10 or newer and install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Keep these files in `models/`: `resnet50_features.onnx`, `encoder.onnx`, `decoder_step.onnx`, and `vocab.json`.
3. Start the server from the project directory:

   ```powershell
   uvicorn server:app --reload
   ```

4. Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

You can also run `python app.py`. The `app.py` module continues to export `preprocess()` and `caption()` for existing Python callers.

## API

- `GET /api/health` reports whether the service is running.
- `POST /api/caption` accepts multipart fields `image` and `beam` (1-5), and returns the caption, words, 49-cell attention grids, and inference time.

Quick test (replace the image path with a local JPG, PNG, or WebP file):

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/caption -F "image=@.\photo.jpg" -F "beam=3"
```

Uploads are limited to 10 MB. The attention map is the decoder's 7x7 spatial attention, resized in the browser for display.

## Screenshot
<img width="1426" height="830" alt="Screenshot 2026-12-15 040130" src="https://github.com/user-attachments/assets/f295ebba-be09-4f1c-b642-93693a288dc8" />

<!-- Screenshot placeholder: add a screenshot of the running application here. -->
