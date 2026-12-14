(() => {
  "use strict";

  const MAX_FILE_BYTES = 10 * 1024 * 1024;
  const HISTORY_KEY = "vision-lab-caption-history-v1";
  const THEME_KEY = "vision-lab-theme";
  const allowedExtensions = /\.(jpe?g|png|webp)$/i;
  const $ = (id) => document.getElementById(id);

  const imageInput = $("image-input");
  const dropzone = $("dropzone");
  const preview = $("image-preview");
  const generateButton = $("generate-button");
  const resultSection = $("result-section");
  const loadingState = $("loading-state");
  const errorState = $("error-state");
  const successState = $("success-state");
  const attentionImage = $("attention-image");
  const heatmapCanvas = $("heatmap-canvas");
  const wordList = $("word-list");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  let selectedFile = null;
  let previewUrl = null;
  let activeRequest = null;
  let currentResult = null;
  let currentAttentionIndex = 0;
  let resizeObserver = null;

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    $("theme-toggle").setAttribute(
      "aria-label",
      theme === "dark" ? "Switch to light theme" : "Switch to dark theme"
    );
    document.querySelector('meta[name="theme-color"]').content =
      theme === "dark" ? "#11131a" : "#f5f6fa";
  }

  const savedTheme = localStorage.getItem(THEME_KEY);
  applyTheme(savedTheme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  $("theme-toggle").addEventListener("click", () => {
    const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    localStorage.setItem(THEME_KEY, theme);
    applyTheme(theme);
  });

  function setSelectedFile(file) {
    if (!file) return;
    const suffix = file.name ? file.name.match(/\.[^.]+$/)?.[0] || "" : "";
    if (!allowedExtensions.test(suffix) ||
        (file.type && !["image/jpeg", "image/png", "image/webp"].includes(file.type))) {
      showInputError("Choose a JPG, PNG, or WebP image.");
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      showInputError("That image is larger than 10 MB. Choose a smaller file.");
      return;
    }
    activeRequest?.abort();
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    selectedFile = file;
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    $("upload-empty").hidden = true;
    $("preview-wrap").hidden = false;
    $("file-actions").hidden = false;
    $("file-name").textContent = file.name || "Pasted image";
    generateButton.disabled = false;
    resultSection.hidden = true;
  }

  function showInputError(message) {
    resultSection.hidden = false;
    loadingState.hidden = true;
    successState.hidden = true;
    errorState.hidden = false;
    $("error-message").textContent = message;
  }

  function clearSelection() {
    activeRequest?.abort();
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    selectedFile = null;
    preview.removeAttribute("src");
    $("upload-empty").hidden = false;
    $("preview-wrap").hidden = true;
    $("file-actions").hidden = true;
    imageInput.value = "";
    generateButton.disabled = true;
    resultSection.hidden = true;
  }

  dropzone.addEventListener("click", (event) => {
    if (!event.target.closest(".file-actions")) imageInput.click();
  });
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      imageInput.click();
    }
  });
  imageInput.addEventListener("change", () => {
    setSelectedFile(imageInput.files[0]);
    imageInput.value = "";
  });
  $("replace-image").addEventListener("click", () => imageInput.click());
  $("remove-image").addEventListener("click", clearSelection);

  ["dragenter", "dragover"].forEach((name) =>
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragging");
    })
  );
  ["dragleave", "drop"].forEach((name) =>
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragging");
    })
  );
  dropzone.addEventListener("drop", (event) => setSelectedFile(event.dataTransfer.files[0]));
  document.addEventListener("paste", (event) => {
    const image = Array.from(event.clipboardData?.items || [])
      .find((item) => item.type.startsWith("image/"));
    if (image) {
      const file = image.getAsFile();
      if (file) setSelectedFile(new File([file], `pasted-image.${file.type.split("/")[1]}`, { type: file.type }));
    }
  });

  document.querySelectorAll("[data-sample]").forEach((button) => {
    button.addEventListener("click", async () => {
      button.disabled = true;
      try {
        const name = button.dataset.sample;
        const response = await fetch(`/static/samples/${encodeURIComponent(name)}`);
        if (!response.ok) throw new Error("Sample image is not available.");
        const blob = await response.blob();
        setSelectedFile(new File([blob], name, { type: blob.type }));
      } catch (error) {
        showInputError(error.message || "Could not load this sample image.");
      } finally {
        button.disabled = false;
      }
    });
  });

  $("beam-width").addEventListener("input", (event) => {
    const value = Number(event.target.value);
    $("beam-value").textContent = String(value);
    $("beam-value").nextElementSibling.textContent =
      value === 1 ? " greedy" : value === 5 ? " broad search" : " balanced";
  });

  function setLoading(isLoading) {
    resultSection.hidden = false;
    loadingState.hidden = !isLoading;
    errorState.hidden = true;
    successState.hidden = true;
    $("cancel-button").hidden = !isLoading;
    generateButton.disabled = isLoading || !selectedFile;
    generateButton.querySelector("span").textContent = isLoading ? "Generating…" : "Generate caption";
  }

  async function generateCaption() {
    if (!selectedFile || activeRequest) return;
    activeRequest = new AbortController();
    setLoading(true);
    const payload = new FormData();
    payload.append("image", selectedFile);
    payload.append("beam", $("beam-width").value);
    try {
      const response = await fetch("/api/caption", {
        method: "POST",
        body: payload,
        signal: activeRequest.signal,
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || data.detail || "Caption generation failed. Please try again.");
      currentResult = data;
      displayResult(data, previewUrl);
      saveHistory(data, previewUrl);
    } catch (error) {
      if (error.name === "AbortError") {
        resultSection.hidden = true;
        return;
      }
      setLoading(false);
      errorState.hidden = false;
      $("error-message").textContent = error.message || "A connection problem occurred. Please try again.";
    } finally {
      activeRequest = null;
      $("cancel-button").hidden = true;
      generateButton.disabled = !selectedFile;
      generateButton.querySelector("span").textContent = "Generate caption";
    }
  }

  generateButton.addEventListener("click", generateCaption);
  $("cancel-button").addEventListener("click", () => activeRequest?.abort());
  $("retry-button").addEventListener("click", generateCaption);
  $("copy-button").addEventListener("click", async () => {
    if (!currentResult) return;
    try {
      await navigator.clipboard.writeText(currentResult.caption);
      $("copy-status").textContent = "Copied";
      window.setTimeout(() => { $("copy-status").textContent = ""; }, 1600);
    } catch {
      $("copy-status").textContent = "Clipboard unavailable";
    }
  });

  function revealCaption(text) {
    const node = $("caption-text");
    node.replaceChildren();
    const words = text.split(/\s+/);
    if (reducedMotion.matches) {
      node.textContent = text;
      return;
    }
    words.forEach((word, index) => {
      const span = document.createElement("span");
      span.className = "caption-word";
      span.style.animationDelay = `${Math.min(index * 45, 360)}ms`;
      span.textContent = word;
      node.append(span, document.createTextNode(index < words.length - 1 ? " " : ""));
    });
  }

  function displayResult(data, imageUrl) {
    resultSection.hidden = false;
    loadingState.hidden = true;
    errorState.hidden = true;
    successState.hidden = false;
    revealCaption(data.caption);
    $("inference-time").textContent = `${Number(data.seconds).toFixed(2)} s`;
    $("copy-status").textContent = "";
    attentionImage.src = imageUrl || "";
    currentAttentionIndex = 0;
    renderWordChips(data.words || [], data.attention || []);
    $("attention-empty").hidden = Boolean((data.attention || []).length);
    updateHeatmap();
    if (resizeObserver) resizeObserver.disconnect();
    resizeObserver = new ResizeObserver(updateHeatmap);
    resizeObserver.observe(attentionImage);
    attentionImage.onload = updateHeatmap;
  }

  function renderWordChips(words, attentions) {
    wordList.replaceChildren();
    words.forEach((word, index) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "word-chip";
      chip.textContent = word;
      chip.setAttribute("aria-pressed", index === currentAttentionIndex ? "true" : "false");
      chip.setAttribute("aria-label", `Show attention for word ${word}`);
      chip.addEventListener("mouseenter", () => selectAttention(index));
      chip.addEventListener("focus", () => selectAttention(index));
      chip.addEventListener("click", () => selectAttention(index));
      wordList.append(chip);
    });
  }

  function selectAttention(index) {
    currentAttentionIndex = index;
    wordList.querySelectorAll(".word-chip").forEach((chip, chipIndex) => {
      chip.setAttribute("aria-pressed", chipIndex === index ? "true" : "false");
    });
    updateHeatmap();
  }

  function updateHeatmap() {
    if (!attentionImage.complete || !attentionImage.naturalWidth) return;
    const availableWidth = attentionImage.parentElement.parentElement.clientWidth;
    const imageRatio = attentionImage.naturalWidth / attentionImage.naturalHeight;
    const fitScale = Math.min(availableWidth / attentionImage.naturalWidth, 280 / attentionImage.naturalHeight);
    const width = Math.max(1, Math.round(attentionImage.naturalWidth * fitScale));
    const height = Math.max(1, Math.round(attentionImage.naturalHeight * fitScale));
    attentionImage.parentElement.style.width = `${width}px`;
    attentionImage.parentElement.style.height = `${height}px`;
    attentionImage.parentElement.style.marginInline = "auto";
    attentionImage.style.width = `${width}px`;
    attentionImage.style.height = `${height}px`;
    attentionImage.style.objectFit = "fill";
    const scale = window.devicePixelRatio || 1;
    heatmapCanvas.width = Math.round(width * scale);
    heatmapCanvas.height = Math.round(height * scale);
    heatmapCanvas.style.width = `${width}px`;
    heatmapCanvas.style.height = `${height}px`;
    const context = heatmapCanvas.getContext("2d");
    context.clearRect(0, 0, heatmapCanvas.width, heatmapCanvas.height);
    if (!Number.isFinite(imageRatio)) return;
    const attention = currentResult?.attention?.[currentAttentionIndex];
    if (!$("heatmap-toggle").checked || !attention || attention.length !== 49) return;

    const imageData = context.createImageData(heatmapCanvas.width, heatmapCanvas.height);
    const min = Math.min(...attention);
    const max = Math.max(...attention);
    const range = max - min || 1;
    const opacity = Number($("heatmap-opacity").value) / 100;
    for (let y = 0; y < heatmapCanvas.height; y++) {
      const gy = (y / Math.max(1, heatmapCanvas.height - 1)) * 6;
      const y0 = Math.floor(gy), y1 = Math.min(6, y0 + 1), fy = gy - y0;
      for (let x = 0; x < heatmapCanvas.width; x++) {
        const gx = (x / Math.max(1, heatmapCanvas.width - 1)) * 6;
        const x0 = Math.floor(gx), x1 = Math.min(6, x0 + 1), fx = gx - x0;
        const top = attention[y0 * 7 + x0] * (1 - fx) + attention[y0 * 7 + x1] * fx;
        const bottom = attention[y1 * 7 + x0] * (1 - fx) + attention[y1 * 7 + x1] * fx;
        const value = Math.max(0, Math.min(1, ((top * (1 - fy) + bottom * fy) - min) / range));
        const index = (y * heatmapCanvas.width + x) * 4;
        imageData.data[index] = Math.round(47 + 208 * value);
        imageData.data[index + 1] = Math.round(89 + 89 * (1 - value));
        imageData.data[index + 2] = Math.round(225 - 168 * value);
        imageData.data[index + 3] = Math.round(255 * opacity * (0.18 + 0.62 * value));
      }
    }
    context.putImageData(imageData, 0, 0);
  }

  $("heatmap-toggle").addEventListener("change", updateHeatmap);
  window.addEventListener("resize", updateHeatmap);
  $("heatmap-opacity").addEventListener("input", (event) => {
    $("opacity-value").textContent = `${event.target.value}%`;
    updateHeatmap();
  });

  function readHistory() {
    try {
      const items = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
      return Array.isArray(items) ? items.slice(0, 8) : [];
    } catch {
      return [];
    }
  }

  function makeThumbnail(imageUrl) {
    return new Promise((resolve) => {
      const image = new Image();
      image.onload = () => {
        const canvas = document.createElement("canvas");
        const ratio = Math.min(1, 360 / Math.max(image.naturalWidth, image.naturalHeight));
        canvas.width = Math.max(1, Math.round(image.naturalWidth * ratio));
        canvas.height = Math.max(1, Math.round(image.naturalHeight * ratio));
        canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
        resolve(canvas.toDataURL("image/jpeg", 0.68));
      };
      image.onerror = () => resolve("");
      image.src = imageUrl;
    });
  }

  async function saveHistory(data, imageUrl) {
    if (!imageUrl) return;
    const thumbnail = await makeThumbnail(imageUrl);
    if (!thumbnail) return;
    const history = [{
      caption: data.caption,
      words: data.words || [],
      attention: data.attention || [],
      seconds: data.seconds,
      image: thumbnail,
      created: Date.now(),
    }, ...readHistory()].slice(0, 8);
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
      renderHistory(history);
    } catch {
      $("history-section").hidden = true;
    }
  }

  function renderHistory(items = readHistory()) {
    const list = $("history-list");
    list.replaceChildren();
    $("history-section").hidden = items.length === 0;
    items.forEach((item) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "history-card";
      const image = document.createElement("img");
      image.src = item.image;
      image.alt = "";
      const caption = document.createElement("span");
      caption.textContent = item.caption;
      button.append(image, caption);
      button.addEventListener("click", () => {
        currentResult = item;
        displayResult(item, item.image);
        window.scrollTo({ top: resultSection.offsetTop - 20, behavior: reducedMotion.matches ? "auto" : "smooth" });
      });
      list.append(button);
    });
  }

  $("clear-history").addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory([]);
  });

  renderHistory();
})();
