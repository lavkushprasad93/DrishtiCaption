import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { captionWithAttention } from "../captioner.js";

test("caption inference preserves the sample result and word attention shape", async () => {
  const image = await readFile(new URL("../static/samples/flickr-demo.jpg", import.meta.url));
  const result = await captionWithAttention(image, 3);

  assert.equal(result.caption, "A person in a red shirt is sitting on a red mat.");
  assert.deepEqual(result.words, [
    "a", "person", "in", "a", "red", "shirt", "is", "sitting", "on", "a", "red", "mat",
  ]);
  assert.equal(result.attention.length, result.words.length);
  assert.ok(result.attention.every((grid) => grid.length === 49));
  assert.ok(result.seconds >= 0);
});

test("caption inference rejects beam widths outside the supported range", async () => {
  await assert.rejects(captionWithAttention(Buffer.alloc(0), 6), {
    name: "RangeError",
    message: "Beam width must be between 1 and 5.",
  });
});
