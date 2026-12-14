import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import express from "express";
import multer from "multer";
import { captionWithAttention, ImageInputError, initializeModel } from "./captioner.js";

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const allowedExtensions = new Set([".jpg", ".jpeg", ".png", ".webp"]);
const app = express();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_UPLOAD_BYTES },
});

app.get("/api/health", (_request, response) => {
  response.json({ status: "ok" });
});

app.post("/api/caption", upload.single("image"), async (request, response, next) => {
  if (!request.file) {
    response.status(422).json({ error: "Provide an image and a beam width from 1 to 5." });
    return;
  }

  const extension = path.extname(request.file.originalname).toLowerCase();
  if (!allowedExtensions.has(extension)) {
    response.status(415).json({ error: "Unsupported file type. Upload a JPG, PNG, or WebP image." });
    return;
  }

  const beamWidth = request.body.beam === undefined ? 1 : Number(request.body.beam);
  if (!Number.isInteger(beamWidth) || beamWidth < 1 || beamWidth > 5) {
    response.status(422).json({ error: "Invalid request. Provide an image and a beam width from 1 to 5." });
    return;
  }

  try {
    response.json(await captionWithAttention(request.file.buffer, beamWidth));
  } catch (error) {
    if (error instanceof ImageInputError) {
      response.status(error.status).json({ error: error.message });
      return;
    }
    next(error);
  }
});

app.use("/static", express.static(path.join(ROOT, "static"), { index: false }));

const clientBuild = path.join(ROOT, "client", "dist");
if (existsSync(clientBuild)) {
  app.use(express.static(clientBuild));
  app.use((request, response, next) => {
    if (request.method !== "GET" || request.path.startsWith("/api/")) {
      next();
      return;
    }
    response.sendFile(path.join(clientBuild, "index.html"), (error) => {
      if (error) next(error);
    });
  });
}

app.use((error, _request, response, _next) => {
  if (error instanceof multer.MulterError) {
    const status = error.code === "LIMIT_FILE_SIZE" ? 413 : 400;
    response.status(status).json({
      error: status === 413
        ? "Image is too large. Maximum size is 10 MB."
        : "The uploaded image could not be processed.",
    });
    return;
  }
  console.error("Request failed:", error);
  response.status(500).json({ error: "The request could not be completed." });
});

export async function startServer() {
  await initializeModel();
  const port = Number(process.env.PORT || 8000);
  const host = process.env.HOST || "0.0.0.0";
  return app.listen(port, host, () => {
    console.log(`DrishtiCaption API listening on http://${host}:${port}`);
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  startServer().catch((error) => {
    console.error("Could not start DrishtiCaption:", error);
    process.exitCode = 1;
  });
}
