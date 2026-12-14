"""Compatibility entry point for the ONNX image captioner.

Run ``python app.py`` or ``uvicorn server:app --reload`` to start the web app.
"""

from captioner import caption, caption_with_attention, preprocess

__all__ = ["caption", "caption_with_attention", "preprocess"]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
