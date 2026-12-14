"""FastAPI application for the browser-based image captioning demo."""

import logging
import time
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.exceptions import HTTPException as StarletteHTTPException

from captioner import caption_with_attention

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
STATIC_DIR = ROOT / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}

app = FastAPI(title="Image Captioning with Attention")


@app.exception_handler(HTTPException)
@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request, exc):
    detail = exc.detail if isinstance(exc.detail, str) else "The request could not be completed."
    return JSONResponse(status_code=exc.status_code, content={"error": detail})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid request. Provide an image and a beam width from 1 to 5."},
    )


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/caption")
def generate_caption(
    image: UploadFile = File(...),
    beam: int = Form(default=1, ge=1, le=5),
):
    extension = Path(image.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415, detail="Unsupported file type. Upload a JPG, PNG, or WebP image."
        )

    contents = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large. Maximum size is 10 MB.")
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        with Image.open(BytesIO(contents)) as uploaded:
            if uploaded.format not in ALLOWED_PIL_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported image format. Upload a JPG, PNG, or WebP image.",
                )
            uploaded.verify()
        with Image.open(BytesIO(contents)) as uploaded:
            source_image = uploaded.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=400, detail="This file could not be read as a valid image."
        ) from exc

    started = time.perf_counter()
    try:
        text, words, attention = caption_with_attention(source_image, beam)
    except Exception:
        logger.exception("ONNX caption generation failed")
        raise HTTPException(
            status_code=500, detail="Caption generation failed. Please try again."
        ) from None

    return {
        "caption": text,
        "words": words,
        "attention": attention,
        "seconds": round(time.perf_counter() - started, 3),
    }


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
