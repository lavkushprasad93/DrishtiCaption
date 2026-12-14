"""ONNX Runtime inference for the ResNet50-attention-GRU captioning model."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_DIR = Path(__file__).parent / "models"
if not (MODEL_DIR / "encoder.onnx").exists():
    MODEL_DIR = Path(__file__).parent

CPU_PROVIDERS = ["CPUExecutionProvider"]
cnn_session = ort.InferenceSession(
    str(MODEL_DIR / "resnet50_features.onnx"), providers=CPU_PROVIDERS
)
encoder_session = ort.InferenceSession(
    str(MODEL_DIR / "encoder.onnx"), providers=CPU_PROVIDERS
)
decoder_session = ort.InferenceSession(
    str(MODEL_DIR / "decoder_step.onnx"), providers=CPU_PROVIDERS
)

VOCAB = json.loads((MODEL_DIR / "vocab.json").read_text(encoding="utf-8"))
ITOS = VOCAB["itos"]
MAX_STEPS = int(VOCAB["max_steps"])
N_STATES = int(VOCAB["n_states"])
PAD, UNK, START, END = (
    VOCAB["special"][key] for key in ("pad", "unk", "start", "end")
)
BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)


def preprocess(img: Image.Image) -> np.ndarray:
    """Resize to 224x224, convert RGB to BGR and subtract ImageNet means."""
    array = np.asarray(img.convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.float32)
    array = array[..., ::-1] - BGR_MEAN
    return array[None]


def _generate(img: Image.Image, beam: int) -> tuple[str, list[str], list[list[float]]]:
    if not 1 <= beam <= 5:
        raise ValueError("Beam width must be between 1 and 5.")

    features = cnn_session.run(None, {"image": preprocess(img)})[0]
    encoder_outputs = encoder_session.run(
        None, {"feats": features.astype(np.float32)}
    )
    encoded_features = encoder_outputs[0]
    initial_states = list(encoder_outputs[1 : 1 + N_STATES])

    def step(token: int, states: list[np.ndarray]):
        outputs = decoder_session.run(
            None,
            {
                "token": np.array([token], dtype=np.int32),
                "enc_feats": encoded_features,
                **{f"state{index}": state for index, state in enumerate(states)},
            },
        )
        logits = outputs[0][0].astype(np.float64)
        logits[[PAD, UNK, START]] = -1e9
        log_probabilities = logits - logits.max()
        log_probabilities -= np.log(np.exp(log_probabilities).sum())
        attention = np.asarray(
            outputs[1 + N_STATES], dtype=np.float32
        ).reshape(49)
        return (
            log_probabilities,
            list(outputs[1 : 1 + N_STATES]),
            attention.tolist(),
        )

    # Keep the original beam scoring and token selection; attention is tracked
    # alongside each candidate so it remains aligned with the selected words.
    beams = [(0.0, [START], initial_states, False, [])]
    for _ in range(MAX_STEPS):
        candidates = []
        for score, tokens, states, finished, attentions in beams:
            if finished:
                candidates.append((score, tokens, states, True, attentions))
                continue
            log_probabilities, next_states, attention = step(tokens[-1], states)
            for token in np.argsort(log_probabilities)[-beam:]:
                candidates.append(
                    (
                        score + log_probabilities[token],
                        tokens + [int(token)],
                        next_states,
                        int(token) == END,
                        attentions + [attention],
                    )
                )
        beams = sorted(
            candidates, key=lambda candidate: candidate[0] / len(candidate[1]), reverse=True
        )[:beam]
        if all(candidate[3] for candidate in beams):
            break

    tokens = beams[0][1][1:]
    token_attentions = beams[0][4]
    word_pairs = [
        (ITOS[token], attention)
        for token, attention in zip(tokens, token_attentions)
        if token != END
    ]
    words = [word for word, _ in word_pairs]
    attentions = [attention for _, attention in word_pairs]
    text = " ".join(words).strip().capitalize() + "." if words else "(no caption)"
    return text, words, attentions


def caption(img: Image.Image, beam: int = 1) -> str:
    """Generate a caption, preserving the original string-returning API."""
    return _generate(img, beam)[0]


def caption_with_attention(
    img: Image.Image, beam: int = 1
) -> tuple[str, list[str], list[list[float]]]:
    """Generate a caption and one 7x7 attention grid for each visible word."""
    return _generate(img, beam)
