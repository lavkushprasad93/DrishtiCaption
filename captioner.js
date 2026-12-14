import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-node";
import sharp from "sharp";

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const MODEL_DIR = path.join(ROOT, "models");
const IMAGE_SIZE = 224;
const MAX_IMAGE_PIXELS = 40_000_000;
const MAX_IMAGE_DIMENSION = 20_000;
const BGR_MEAN = [103.939, 116.779, 123.68];

const vocab = JSON.parse(await readFile(path.join(MODEL_DIR, "vocab.json"), "utf8"));
const { itos: wordsById, max_steps: maxSteps, n_states: numberOfStates, special } = vocab;
const { pad: padId, unk: unknownId, start: startId, end: endId } = special;

let modelSessionsPromise;

export class ImageInputError extends Error {
  constructor(message, status = 400) {
    super(message);
    this.name = "ImageInputError";
    this.status = status;
  }
}

export function initializeModel() {
  if (!modelSessionsPromise) {
    modelSessionsPromise = Promise.all([
      ort.InferenceSession.create(path.join(MODEL_DIR, "resnet50_features.onnx"), {
        executionProviders: ["cpu"],
      }),
      ort.InferenceSession.create(path.join(MODEL_DIR, "encoder.onnx"), {
        executionProviders: ["cpu"],
      }),
      ort.InferenceSession.create(path.join(MODEL_DIR, "decoder_step.onnx"), {
        executionProviders: ["cpu"],
      }),
    ]);
  }
  return modelSessionsPromise;
}

function bilinearContributions(inputSize, outputSize) {
  const scale = inputSize / outputSize;
  const filterScale = Math.max(scale, 1);
  const support = filterScale;

  return Array.from({ length: outputSize }, (_, outputIndex) => {
    const center = (outputIndex + 0.5) * scale;
    const first = Math.max(0, Math.trunc(center - support + 0.5));
    const last = Math.min(inputSize, Math.trunc(center + support + 0.5));
    const contributions = [];
    let total = 0;

    for (let inputIndex = first; inputIndex < last; inputIndex += 1) {
      const weight = Math.max(
        0,
        1 - Math.abs((inputIndex + 0.5 - center) / filterScale),
      );
      contributions.push({ index: inputIndex, weight });
      total += weight;
    }

    return contributions.map(({ index, weight }) => ({ index, weight: weight / total }));
  });
}

function resizeBilinear(pixels, width, height) {
  const channels = 3;
  const horizontalContributions = bilinearContributions(width, IMAGE_SIZE);
  const verticalContributions = bilinearContributions(height, IMAGE_SIZE);
  const horizontal = Buffer.alloc(IMAGE_SIZE * height * channels);
  const resized = Buffer.alloc(IMAGE_SIZE * IMAGE_SIZE * channels);

  for (let y = 0; y < height; y += 1) {
    const sourceRowOffset = y * width * channels;
    const destinationRowOffset = y * IMAGE_SIZE * channels;
    for (let x = 0; x < IMAGE_SIZE; x += 1) {
      let red = 0;
      let green = 0;
      let blue = 0;
      for (const { index, weight } of horizontalContributions[x]) {
        const sourceOffset = sourceRowOffset + index * channels;
        red += pixels[sourceOffset] * weight;
        green += pixels[sourceOffset + 1] * weight;
        blue += pixels[sourceOffset + 2] * weight;
      }
      const destinationOffset = destinationRowOffset + x * channels;
      horizontal[destinationOffset] = Math.floor(red + 0.5);
      horizontal[destinationOffset + 1] = Math.floor(green + 0.5);
      horizontal[destinationOffset + 2] = Math.floor(blue + 0.5);
    }
  }

  for (let y = 0; y < IMAGE_SIZE; y += 1) {
    const destinationRowOffset = y * IMAGE_SIZE * channels;
    for (let x = 0; x < IMAGE_SIZE; x += 1) {
      let red = 0;
      let green = 0;
      let blue = 0;
      for (const { index, weight } of verticalContributions[y]) {
        const sourceOffset = (index * IMAGE_SIZE + x) * channels;
        red += horizontal[sourceOffset] * weight;
        green += horizontal[sourceOffset + 1] * weight;
        blue += horizontal[sourceOffset + 2] * weight;
      }
      const destinationOffset = destinationRowOffset + x * channels;
      resized[destinationOffset] = Math.floor(red + 0.5);
      resized[destinationOffset + 1] = Math.floor(green + 0.5);
      resized[destinationOffset + 2] = Math.floor(blue + 0.5);
    }
  }

  return resized;
}

async function preprocess(imageBuffer) {
  let metadata;
  try {
    metadata = await sharp(imageBuffer, { limitInputPixels: MAX_IMAGE_PIXELS }).metadata();
  } catch {
    throw new ImageInputError("This file could not be read as a valid image.");
  }

  if (!["jpeg", "png", "webp"].includes(metadata.format)) {
    throw new ImageInputError("Unsupported image format. Upload a JPG, PNG, or WebP image.", 415);
  }
  if (
    !metadata.width
    || !metadata.height
    || metadata.width > MAX_IMAGE_DIMENSION
    || metadata.height > MAX_IMAGE_DIMENSION
    || metadata.width * metadata.height > MAX_IMAGE_PIXELS
  ) {
    throw new ImageInputError("This image is too large to process.");
  }

  let decoded;
  try {
    decoded = await sharp(imageBuffer, { limitInputPixels: MAX_IMAGE_PIXELS })
      .toColourspace("srgb")
      .removeAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });
  } catch {
    throw new ImageInputError("This file could not be read as a valid image.");
  }

  if (decoded.info.channels !== 3) {
    throw new ImageInputError("This image could not be converted to RGB.");
  }

  const resized = resizeBilinear(decoded.data, decoded.info.width, decoded.info.height);
  const pixels = new Float32Array(resized.length);
  for (let offset = 0; offset < resized.length; offset += 3) {
    pixels[offset] = resized[offset + 2] - BGR_MEAN[0];
    pixels[offset + 1] = resized[offset + 1] - BGR_MEAN[1];
    pixels[offset + 2] = resized[offset] - BGR_MEAN[2];
  }
  return pixels;
}

function logSoftmax(values) {
  const logits = Array.from(values);
  logits[padId] = -1e9;
  logits[unknownId] = -1e9;
  logits[startId] = -1e9;
  const maximum = Math.max(...logits);
  const logNormalizer = Math.log(
    logits.reduce((sum, value) => sum + Math.exp(value - maximum), 0),
  );
  return logits.map((value) => value - maximum - logNormalizer);
}

function bestTokenIds(logProbabilities, limit) {
  const topTokens = [];
  for (let tokenId = 0; tokenId < logProbabilities.length; tokenId += 1) {
    if (
      topTokens.length === limit
      && logProbabilities[tokenId] <= logProbabilities[topTokens[0]]
    ) {
      continue;
    }
    let insertionIndex = 0;
    while (
      insertionIndex < topTokens.length
      && logProbabilities[topTokens[insertionIndex]] <= logProbabilities[tokenId]
    ) {
      insertionIndex += 1;
    }
    topTokens.splice(insertionIndex, 0, tokenId);
    if (topTokens.length > limit) topTokens.shift();
  }
  return topTokens;
}

export async function captionWithAttention(imageBuffer, beamWidth = 1) {
  if (!Number.isInteger(beamWidth) || beamWidth < 1 || beamWidth > 5) {
    throw new RangeError("Beam width must be between 1 and 5.");
  }

  const started = performance.now();
  const [cnnSession, encoderSession, decoderSession] = await initializeModel();
  const image = await preprocess(imageBuffer);
  const cnnResult = await cnnSession.run({
    image: new ort.Tensor("float32", image, [1, IMAGE_SIZE, IMAGE_SIZE, 3]),
  });
  const features = cnnResult[cnnSession.outputNames[0]].data;

  const encoderResult = await encoderSession.run({
    feats: new ort.Tensor("float32", features, [1, 49, 2048]),
  });
  const encodedFeatures = encoderResult[encoderSession.outputNames[0]].data;
  const initialStates = encoderSession.outputNames
    .slice(1, 1 + numberOfStates)
    .map((name) => encoderResult[name].data);

  const beams = [{
    score: 0,
    tokens: [startId],
    states: initialStates,
    finished: false,
    attentions: [],
  }];

  for (let stepIndex = 0; stepIndex < maxSteps; stepIndex += 1) {
    const candidates = [];
    for (const beam of beams) {
      if (beam.finished) {
        candidates.push(beam);
        continue;
      }

      const feeds = {
        token: new ort.Tensor("int32", Int32Array.of(beam.tokens.at(-1)), [1]),
        enc_feats: new ort.Tensor("float32", encodedFeatures, [1, 49, 256]),
      };
      beam.states.forEach((state, index) => {
        feeds[`state${index}`] = new ort.Tensor("float32", state, [1, 256]);
      });

      const output = await decoderSession.run(feeds);
      const logProbabilities = logSoftmax(output[decoderSession.outputNames[0]].data);
      const nextStates = decoderSession.outputNames
        .slice(1, 1 + numberOfStates)
        .map((name) => output[name].data);
      const attention = Array.from(
        output[decoderSession.outputNames[1 + numberOfStates]].data,
      );

      for (const tokenId of bestTokenIds(logProbabilities, beamWidth)) {
        candidates.push({
          score: beam.score + logProbabilities[tokenId],
          tokens: [...beam.tokens, tokenId],
          states: nextStates,
          finished: tokenId === endId,
          attentions: [...beam.attentions, attention],
        });
      }
    }

    beams.splice(
      0,
      beams.length,
      ...candidates
        .sort((left, right) =>
          right.score / right.tokens.length - left.score / left.tokens.length)
        .slice(0, beamWidth),
    );
    if (beams.every((beam) => beam.finished)) break;
  }

  const winningBeam = beams[0];
  const wordPairs = winningBeam.tokens.slice(1).flatMap((tokenId, index) =>
    tokenId === endId
      ? []
      : [{ word: wordsById[tokenId], attention: winningBeam.attentions[index] }],
  );
  const words = wordPairs.map((entry) => entry.word);
  const attentions = wordPairs.map((entry) => entry.attention);
  const text = words.length
    ? `${words.join(" ").toLowerCase().replace(/^./u, (first) => first.toUpperCase())}.`
    : "(no caption)";

  return {
    caption: text,
    words,
    attention: attentions,
    seconds: Number(((performance.now() - started) / 1000).toFixed(3)),
  };
}
