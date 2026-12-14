import React, { useCallback, useEffect, useRef, useState } from "react";

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const HEATMAP_RESOLUTION = 224;
const HISTORY_KEY = "vision-lab-caption-history-v1";
const THEME_KEY = "vision-lab-theme";
const ACCEPTED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
const ACCEPTED_EXTENSIONS = /\.(jpe?g|png|webp)$/i;
const SAMPLE_IMAGES = [
  ["flickr-demo.jpg", "Everyday scene"],
  ["indian-food-demo.jpg", "Indian food"],
  ["classical-dance-demo.jpg", "Classical dance"],
];

function readHistory() {
  try {
    const stored = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    return Array.isArray(stored) ? stored.slice(0, 8) : [];
  } catch {
    return [];
  }
}

function makeThumbnail(imageUrl) {
  return new Promise((resolve) => {
    const image = new Image();
    image.onload = () => {
      const ratio = Math.min(1, 360 / Math.max(image.naturalWidth, image.naturalHeight));
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(image.naturalWidth * ratio));
      canvas.height = Math.max(1, Math.round(image.naturalHeight * ratio));
      canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
      resolve(canvas.toDataURL("image/jpeg", 0.68));
    };
    image.onerror = () => resolve("");
    image.src = imageUrl;
  });
}

function initialTheme() {
  const savedTheme = localStorage.getItem(THEME_KEY);
  return savedTheme || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
}

export default function App() {
  const [theme, setTheme] = useState(initialTheme);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [resultImageUrl, setResultImageUrl] = useState("");
  const [beam, setBeam] = useState(3);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [loadingSample, setLoadingSample] = useState("");
  const [heatmapEnabled, setHeatmapEnabled] = useState(true);
  const [opacity, setOpacity] = useState(58);
  const [copyStatus, setCopyStatus] = useState("");
  const [history, setHistory] = useState(readHistory);
  const fileInputRef = useRef(null);
  const activeRequestRef = useRef(null);
  const attentionImageRef = useRef(null);
  const attentionVisualRef = useRef(null);
  const heatmapCanvasRef = useRef(null);
  const resultSectionRef = useRef(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]').content =
      theme === "dark" ? "#11131a" : "#f5f6fa";
    localStorage.setItem(THEME_KEY, theme);
  }, [theme]);

  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  const updateHeatmap = useCallback(() => {
    const image = attentionImageRef.current;
    const visual = attentionVisualRef.current;
    const canvas = heatmapCanvasRef.current;
    if (!image?.complete || !image.naturalWidth || !visual || !canvas) return;

    const availableWidth = visual.parentElement?.clientWidth || visual.clientWidth || 1;
    const fitScale = Math.min(
      availableWidth / image.naturalWidth,
      280 / image.naturalHeight,
    );
    const width = Math.max(1, Math.round(image.naturalWidth * fitScale));
    const height = Math.max(1, Math.round(image.naturalHeight * fitScale));
    visual.style.width = `${width}px`;
    visual.style.height = `${height}px`;
    visual.style.marginInline = "auto";
    image.style.width = `${width}px`;
    image.style.height = `${height}px`;
    image.style.objectFit = "fill";

    canvas.width = HEATMAP_RESOLUTION;
    canvas.height = HEATMAP_RESOLUTION;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, canvas.width, canvas.height);

    const attention = result?.attention?.[0];
    if (!heatmapEnabled || !attention || attention.length !== 49) return;

    const imageData = context.createImageData(canvas.width, canvas.height);
    const minimum = Math.min(...attention);
    const range = Math.max(...attention) - minimum || 1;
    const alpha = opacity / 100;
    for (let y = 0; y < canvas.height; y += 1) {
      const gridY = (y / Math.max(1, canvas.height - 1)) * 6;
      const y0 = Math.floor(gridY);
      const y1 = Math.min(6, y0 + 1);
      const fy = gridY - y0;
      for (let x = 0; x < canvas.width; x += 1) {
        const gridX = (x / Math.max(1, canvas.width - 1)) * 6;
        const x0 = Math.floor(gridX);
        const x1 = Math.min(6, x0 + 1);
        const fx = gridX - x0;
        const top = attention[y0 * 7 + x0] * (1 - fx) + attention[y0 * 7 + x1] * fx;
        const bottom = attention[y1 * 7 + x0] * (1 - fx) + attention[y1 * 7 + x1] * fx;
        const value = Math.max(0, Math.min(1, ((top * (1 - fy) + bottom * fy) - minimum) / range));
        const index = (y * canvas.width + x) * 4;
        imageData.data[index] = Math.round(47 + 208 * value);
        imageData.data[index + 1] = Math.round(89 + 89 * (1 - value));
        imageData.data[index + 2] = Math.round(225 - 168 * value);
        imageData.data[index + 3] = Math.round(255 * alpha * (0.18 + 0.62 * value));
      }
    }
    context.putImageData(imageData, 0, 0);
  }, [heatmapEnabled, opacity, result]);

  useEffect(() => {
    const image = attentionImageRef.current;
    if (!image) return undefined;
    const observer = new ResizeObserver(updateHeatmap);
    observer.observe(image);
    image.addEventListener("load", updateHeatmap);
    window.addEventListener("resize", updateHeatmap);
    updateHeatmap();
    return () => {
      observer.disconnect();
      image.removeEventListener("load", updateHeatmap);
      window.removeEventListener("resize", updateHeatmap);
    };
  }, [resultImageUrl, updateHeatmap]);

  const stopActiveRequest = useCallback(() => {
    activeRequestRef.current?.abort();
    activeRequestRef.current = null;
    setIsGenerating(false);
  }, []);

  const selectFile = useCallback((file) => {
    if (!file) return;
    const validType = !file.type || ACCEPTED_TYPES.has(file.type);
    if (!ACCEPTED_EXTENSIONS.test(file.name || "") || !validType) {
      setError("Choose a JPG, PNG, or WebP image.");
      setResult(null);
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setError("That image is larger than 10 MB. Choose a smaller file.");
      setResult(null);
      return;
    }

    stopActiveRequest();
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResultImageUrl("");
    setResult(null);
    setError("");
  }, [stopActiveRequest]);

  useEffect(() => {
    function handlePaste(event) {
      const imageItem = Array.from(event.clipboardData?.items || [])
        .find((item) => ACCEPTED_TYPES.has(item.type));
      const image = imageItem?.getAsFile();
      if (image) {
        const extension = image.type.split("/")[1].replace("jpeg", "jpg");
        selectFile(new File([image], `pasted-image.${extension}`, { type: image.type }));
      }
    }
    document.addEventListener("paste", handlePaste);
    return () => document.removeEventListener("paste", handlePaste);
  }, [selectFile]);

  function clearSelection() {
    stopActiveRequest();
    setSelectedFile(null);
    setPreviewUrl("");
    setResultImageUrl("");
    setResult(null);
    setError("");
    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  async function loadSample(name) {
    setLoadingSample(name);
    setError("");
    try {
      const response = await fetch(`/static/samples/${encodeURIComponent(name)}`);
      if (!response.ok) throw new Error("Sample image is not available.");
      const blob = await response.blob();
      selectFile(new File([blob], name, { type: blob.type }));
    } catch (loadError) {
      setError(loadError.message || "Could not load this sample image.");
      setResult(null);
    } finally {
      setLoadingSample("");
    }
  }

  async function generateCaption() {
    if (!selectedFile || activeRequestRef.current) return;
    const controller = new AbortController();
    activeRequestRef.current = controller;
    setIsGenerating(true);
    setError("");
    setResult(null);
    setResultImageUrl("");

    const payload = new FormData();
    payload.append("image", selectedFile);
    payload.append("beam", String(beam));

    try {
      const response = await fetch("/api/caption", {
        method: "POST",
        body: payload,
        signal: controller.signal,
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(data.error || data.detail || "Caption generation failed. Please try again.");
      }
      if (controller.signal.aborted) return;
      setResult(data);
      setResultImageUrl(previewUrl);
      const thumbnail = await makeThumbnail(previewUrl);
      if (thumbnail && !controller.signal.aborted) {
        const item = {
          caption: data.caption,
          attention: data.attention || [],
          seconds: data.seconds,
          image: thumbnail,
          created: Date.now(),
        };
        const updatedHistory = [item, ...readHistory()].slice(0, 8);
        try {
          localStorage.setItem(HISTORY_KEY, JSON.stringify(updatedHistory));
          setHistory(updatedHistory);
        } catch {
          setHistory([]);
        }
      }
    } catch (requestError) {
      if (requestError.name !== "AbortError") {
        setError(requestError.message || "A connection problem occurred. Please try again.");
      }
    } finally {
      if (activeRequestRef.current === controller) {
        activeRequestRef.current = null;
        setIsGenerating(false);
      }
    }
  }

  async function copyCaption() {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(result.caption);
      setCopyStatus("Copied");
    } catch {
      setCopyStatus("Clipboard unavailable");
    }
    window.setTimeout(() => setCopyStatus(""), 1600);
  }

  function showHistoryItem(item) {
    stopActiveRequest();
    setResult(item);
    setResultImageUrl(item.image);
    setError("");
    window.requestAnimationFrame(() => {
      resultSectionRef.current?.scrollIntoView({
        block: "start",
        behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
      });
    });
  }

  function clearHistory() {
    localStorage.removeItem(HISTORY_KEY);
    setHistory([]);
  }

  const resultVisible = isGenerating || Boolean(result) || Boolean(error);
  const beamCaption = beam === 1 ? " greedy" : beam === 5 ? " broad search" : " balanced";
  const attentionGrids = result?.attention || [];

  return (
    <>
      <a className="skip-link" href="#main">Skip to content</a>
      <div className="page-shell">
        <header className="site-header">
          <a className="brand-mark" href="/" aria-label="DrishtiCaption home">
            <span className="brand-icon" aria-hidden="true">⌁</span>
            <span>DrishtiCaption</span>
          </a>
          <button
            className="theme-toggle icon-button"
            type="button"
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            title="Toggle color theme"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
          >
            <svg className="theme-icon" viewBox="0 0 24 24" aria-hidden="true">
              <path d="M20.1 15.1A8.4 8.4 0 0 1 8.9 3.9 8.5 8.5 0 1 0 20.1 15.1Z" />
            </svg>
          </button>
        </header>

        <main id="main">
          <section className="hero" aria-labelledby="page-title">
            <p className="eyebrow"><span className="eyebrow-dot" aria-hidden="true" />A closer look at vision</p>
            <h1 id="page-title">Image Captioning<br className="desktop-break" /> with Attention</h1>
            <p className="hero-copy">See how a model turns an image into words — one region at a time.</p>
            <ul className="tech-badges" aria-label="Model technologies">
              <li>ResNet50</li><li>GRU</li><li>Bahdanau attention</li><li>ONNX Runtime</li>
            </ul>
          </section>

          <section className="studio-grid" aria-label="Caption studio">
            <div className="panel input-panel">
              <div className="panel-heading">
                <div>
                  <p className="section-kicker">01 / YOUR IMAGE</p>
                  <h2>Start with a picture</h2>
                </div>
                <span className="file-note">JPG, PNG or WebP · up to 10 MB</span>
              </div>

              <input
                ref={fileInputRef}
                className="visually-hidden"
                type="file"
                accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                aria-label="Choose an image"
                onChange={(event) => {
                  selectFile(event.target.files?.[0]);
                  event.target.value = "";
                }}
              />
              <div
                className={`dropzone${dragging ? " is-dragging" : ""}`}
                role="button"
                tabIndex={0}
                aria-label="Choose or drop an image"
                aria-describedby="dropzone-help"
                onClick={() => fileInputRef.current?.click()}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
                onDragEnter={(event) => {
                  event.preventDefault();
                  setDragging(true);
                }}
                onDragOver={(event) => event.preventDefault()}
                onDragLeave={(event) => {
                  event.preventDefault();
                  setDragging(false);
                }}
                onDrop={(event) => {
                  event.preventDefault();
                  setDragging(false);
                  selectFile(event.dataTransfer.files?.[0]);
                }}
              >
                {previewUrl ? (
                  <div className="preview-wrap">
                    <img src={previewUrl} alt="Selected image preview" />
                    <span className="preview-hint">Ready to explore</span>
                  </div>
                ) : (
                  <div className="upload-empty">
                    <span className="upload-icon" aria-hidden="true">
                      <svg viewBox="0 0 32 32"><path d="M16 21V5m0 0-6 6m6-6 6 6M6 20v6h20v-6" /></svg>
                    </span>
                    <strong>Drop an image here</strong>
                    <span id="dropzone-help">or <span className="text-link">browse files</span> · paste with Ctrl+V</span>
                  </div>
                )}
              </div>

              {selectedFile && (
                <div className="file-actions">
                  <span className="file-name">{selectedFile.name || "Pasted image"}</span>
                  <div className="file-action-buttons">
                    <button className="quiet-button" type="button" onClick={() => fileInputRef.current?.click()}>Replace</button>
                    <button className="quiet-button remove-button" type="button" onClick={clearSelection}>Remove</button>
                  </div>
                </div>
              )}

              <div className="sample-row">
                <span className="sample-label">Try a sample</span>
                <div className="sample-buttons" aria-label="Sample images">
                  {SAMPLE_IMAGES.map(([name, label]) => (
                    <button
                      className="sample-button"
                      type="button"
                      key={name}
                      disabled={Boolean(loadingSample)}
                      onClick={() => loadSample(name)}
                    >
                      {loadingSample === name ? "Loading…" : label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="controls-row">
                <label className="beam-control" htmlFor="beam-width">
                  <span className="control-title">
                    Beam width
                    <button
                      className="info-button"
                      type="button"
                      aria-label="Beam width help"
                      title="A wider beam checks more possible next words. 1 is greedy decoding; wider beams can improve phrasing but take longer."
                      onClick={(event) => event.preventDefault()}
                    >i</button>
                  </span>
                  <span className="beam-value">{beam}<span className="beam-caption">{beamCaption}</span></span>
                  <input
                    id="beam-width"
                    type="range"
                    min="1"
                    max="5"
                    step="1"
                    value={beam}
                    onChange={(event) => setBeam(Number(event.target.value))}
                  />
                  <span className="range-ends"><span>1 · greedy</span><span>5 · broader search</span></span>
                </label>
                <button
                  className="primary-button"
                  type="button"
                  disabled={!selectedFile || isGenerating}
                  onClick={generateCaption}
                >
                  <span>{isGenerating ? "Generating…" : "Generate caption"}</span>
                  <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 10h12m-5-5 5 5-5 5" /></svg>
                </button>
              </div>
            </div>

            {resultVisible && (
              <section className="panel result-panel" id="result-section" ref={resultSectionRef} aria-labelledby="result-title">
                <div className="panel-heading result-heading">
                  <div>
                    <p className="section-kicker">02 / THE MODEL&apos;S STORY</p>
                    <h2 id="result-title">Caption &amp; attention</h2>
                  </div>
                  {isGenerating && (
                    <button
                      className="quiet-button cancel-button"
                      type="button"
                      onClick={() => {
                        activeRequestRef.current?.abort();
                        activeRequestRef.current = null;
                        setIsGenerating(false);
                      }}
                    >Cancel</button>
                  )}
                </div>

                {isGenerating && (
                  <div className="loading-state" aria-label="Generating caption">
                    <div className="skeleton-line skeleton-long" />
                    <div className="skeleton-line skeleton-short" />
                    <div className="loading-message"><span className="spinner" aria-hidden="true" /><span>Reading the image…</span></div>
                  </div>
                )}

                {error && !isGenerating && (
                  <div className="error-state" role="alert">
                    <span className="error-mark" aria-hidden="true">!</span>
                    <div><strong>We couldn&apos;t caption that image.</strong><p>{error}</p></div>
                    {selectedFile && (
                      <button className="quiet-button" type="button" onClick={generateCaption}>Try again</button>
                    )}
                  </div>
                )}

                {result && !isGenerating && (
                  <div>
                    <div className="caption-topline">
                      <span className="caption-label">GENERATED CAPTION</span>
                      <span className="inference-time">{Number(result.seconds).toFixed(2)} s</span>
                    </div>
                    <p className="caption-text" aria-live="polite">
                      {result.caption.split(/\s+/).map((word, index, words) => (
                        <React.Fragment key={`${index}-${word}`}>
                          <span
                            className="caption-word"
                            style={{ animationDelay: `${Math.min(index * 45, 360)}ms` }}
                          >{word}</span>
                          {index < words.length - 1 ? " " : ""}
                        </React.Fragment>
                      ))}
                    </p>
                    <div className="caption-actions">
                      <button className="quiet-button copy-button" type="button" onClick={copyCaption}>
                        <svg viewBox="0 0 20 20" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="2" /><path d="M13 7V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h2" /></svg>
                        <span>Copy caption</span>
                      </button>
                      <span className="copy-status" role="status" aria-live="polite">{copyStatus}</span>
                    </div>

                    <div className="attention-block">
                      <div className="attention-heading">
                        <div><span className="caption-label">IMAGE ATTENTION</span><p>Heatmap shows the first generated word&apos;s attention.</p></div>
                        <label className="toggle-control">
                          <input type="checkbox" checked={heatmapEnabled} onChange={(event) => setHeatmapEnabled(event.target.checked)} />
                          <span className="toggle-track" aria-hidden="true" /><span>Heatmap</span>
                        </label>
                      </div>
                      <div className="attention-visual" ref={attentionVisualRef}>
                        {resultImageUrl && (
                          <img
                            ref={attentionImageRef}
                            src={resultImageUrl}
                            alt="Selected image with the model's attention overlay"
                            onLoad={updateHeatmap}
                          />
                        )}
                        <canvas ref={heatmapCanvasRef} aria-hidden="true" />
                        {attentionGrids.length === 0 && (
                          <span className="attention-empty">No word-level attention is available for this caption.</span>
                        )}
                      </div>
                      <label className="opacity-control" htmlFor="heatmap-opacity">
                        <span>Overlay strength</span>
                        <input
                          id="heatmap-opacity"
                          type="range"
                          min="10"
                          max="90"
                          value={opacity}
                          onChange={(event) => setOpacity(Number(event.target.value))}
                        />
                        <span>{opacity}%</span>
                      </label>
                    </div>
                  </div>
                )}
              </section>
            )}
          </section>

          {history.length > 0 && (
            <section className="history-section" aria-labelledby="history-title">
              <div className="section-title-row">
                <div><p className="section-kicker">YOUR RECENT EXPLORATIONS</p><h2 id="history-title">Caption history</h2></div>
                <button className="quiet-button" type="button" onClick={clearHistory}>Clear history</button>
              </div>
              <div className="history-list">
                {history.map((item, index) => (
                  <button className="history-card" type="button" key={`${item.created || index}-${index}`} onClick={() => showHistoryItem(item)}>
                    <img src={item.image} alt="" />
                    <span>{item.caption}</span>
                  </button>
                ))}
              </div>
            </section>
          )}

          <details className="about-section">
            <summary><span><span className="section-kicker">THE DETAILS</span><strong>How it works &amp; what to expect</strong></span><span className="details-chevron" aria-hidden="true">⌄</span></summary>
            <div className="about-content">
              <p className="about-intro">A compact encoder-decoder model converts visual features into a short caption. Explore the attention map to see which image regions influenced each generated word.</p>
              <ol className="pipeline">
                <li><span className="step-number">01</span><strong>Image</strong><span>Your photo is resized and prepared for the model.</span></li>
                <li><span className="step-number">02</span><strong>ResNet50 features</strong><span>ResNet50 describes 49 spatial regions.</span></li>
                <li><span className="step-number">03</span><strong>Attention + GRU</strong><span>Bahdanau attention and a GRU decoder select words.</span></li>
                <li><span className="step-number">04</span><strong>Caption</strong><span>The output is generated one word at a time.</span></li>
              </ol>
              <div className="limitations"><strong>A note on limitations</strong><p>This is a small research demo, not a general-purpose vision system. It was trained on a small dataset; keyword labels are weak, and some Indian food and dance examples use template captions. Captions can be inaccurate or miss important details.</p></div>
            </div>
          </details>

          <footer className="site-footer">
            <span>Built for curiosity, not certainty.</span>
            <span>Runs locally with ONNX Runtime · CPU</span>
            <span>DrishtiCaption © {new Date().getFullYear()} Lavkush Prasad</span>
          </footer>
        </main>
      </div>
    </>
  );
}
