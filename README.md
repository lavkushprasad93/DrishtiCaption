# DrishtiCaption

A React and Express web app for image captioning with word-by-word visual attention. The ResNet50 encoder and GRU decoder run with ONNX Runtime on the CPU.

## Requirements

- Node.js 22.12 or newer
- The model files `resnet50_features.onnx`, `encoder.onnx`, `decoder_step.onnx`, and `vocab.json` in `models/`

## Development

Install dependencies and run the Express API and Vite development server:

```powershell
npm ci
npm run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). The API runs on port 8000 and is proxied by Vite.

Run the inference regression tests with:

```powershell
npm test
```

For production, build the React app and start Express:

```powershell
npm run build
npm start
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## Docker

Build and run the container from the project root:

```powershell
docker build -f docker\Dockerfile -t lavkushp38/drishticaption:latest .
docker run --rm -p 8000:8000 lavkushp38/drishticaption:latest
```

Or use Docker Compose:

```powershell
docker compose -f docker\compose.yaml up --build
```

To publish the image to Docker Hub, sign in with `docker login` and run `docker push lavkushp38/drishticaption:latest`.

## API

- `GET /api/health` reports whether the service is running.
- `POST /api/caption` accepts multipart fields `image` and `beam` (1-5), and returns the caption, words, 49-cell attention grids, and inference time.

Uploads are limited to 10 MB. The attention map is the decoder's 7x7 spatial attention, resized in the browser for display.
## Screenshot
<img width="1426" height="830" alt="Screenshot 2026-12-15 040130" src="https://github.com/user-attachments/assets/f295ebba-be09-4f1c-b642-93693a288dc8" />

<!-- Screenshot placeholder: add a screenshot of the running application here. -->
