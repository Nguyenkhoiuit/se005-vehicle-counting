/**
 * Single-screen UI logic connecting to the FastAPI backend.
 */

const fileInput = document.getElementById("file-input");
const uploadBox = document.getElementById("upload-box");
const samplesList = document.getElementById("samples-list");
const previewWrap = document.getElementById("preview-wrap");
const previewImg = document.getElementById("preview-img");
const previewNote = document.getElementById("preview-note");
const fileNameEl = document.getElementById("file-name");
const countBtn = document.getElementById("count-btn");
const errorAlert = document.getElementById("error-alert");
const resultsSection = document.getElementById("results");
const inferenceBadge = document.getElementById("inference-badge");
const modelNameEl = document.getElementById("model-name");
const modelCaptionEl = document.getElementById("model-caption");
const carCountEl = document.getElementById("car-count");
const containerTruckCountEl = document.getElementById("container-truck-count");
const truckCountEl = document.getElementById("truck-count");
const busCountEl = document.getElementById("bus-count");
const totalCountEl = document.getElementById("total-count");
const resultImg = document.getElementById("result-img");
const confSlider = document.getElementById("conf-slider");
const confValue = document.getElementById("conf-value");
const viewAnnotatedBtn = document.getElementById("view-annotated-btn");
const viewOriginalBtn = document.getElementById("view-original-btn");

const DEFAULT_BTN_TEXT = "Count Vehicles";
const MAX_BYTES = 20 * 1024 * 1024;
const ALLOWED_EXT_REGEX = /\.(jpe?g|jfif|png|webp|heic|heif|bmp|tiff?)$/i;
const ALLOWED_MIME_TYPES = new Set([
  "image/jpeg",
  "image/jpg",
  "image/pjpeg",
  "image/png",
  "image/webp",
  "image/heic",
  "image/heif",
  "image/heic-sequence",
  "image/heif-sequence",
  "image/x-heic",
  "image/x-heif",
  "image/bmp",
  "image/x-ms-bmp",
  "image/tiff",
  "image/x-tiff",
]);

let selectedFile = null;
let previewObjectUrl = null;
let annotatedImageUrl = "";
let serverOriginalImageUrl = "";

function showError(message) {
  errorAlert.textContent = message;
  errorAlert.classList.add("visible");
}

function clearError() {
  errorAlert.textContent = "";
  errorAlert.classList.remove("visible");
}

function resetPreviewNote() {
  previewNote.textContent = "";
  previewNote.classList.remove("visible");
}

previewImg.addEventListener("load", () => {
  if (!selectedFile) return;
  previewImg.style.display = "";
  resetPreviewNote();
});

previewImg.addEventListener("error", () => {
  if (!selectedFile) return;
  previewImg.style.display = "none";
  previewNote.textContent =
    "Browser cannot preview this format directly (e.g., HEIC/TIFF). Click Count Vehicles to analyze and view it.";
  previewNote.classList.add("visible");
});

function setSelectedFile(file) {
  clearError();
  resultsSection.classList.remove("visible");
  annotatedImageUrl = "";
  serverOriginalImageUrl = "";

  if (!file) {
    selectedFile = null;
    countBtn.disabled = true;
    previewImg.removeAttribute("src");
    previewImg.style.display = "";
    resetPreviewNote();
    previewWrap.classList.remove("visible");
    return;
  }

  const fileName = file.name || "";
  const fileType = (file.type || "").toLowerCase();
  const hasExtension = /\.[^.]+$/.test(fileName);
  const hasAllowedExt = ALLOWED_EXT_REGEX.test(fileName);
  const hasAllowedMime = ALLOWED_MIME_TYPES.has(fileType);

  if ((hasExtension && !hasAllowedExt) || (!hasAllowedExt && !hasAllowedMime)) {
    selectedFile = null;
    countBtn.disabled = true;
    previewImg.removeAttribute("src");
    resetPreviewNote();
    previewWrap.classList.remove("visible");
    showError("Please select a valid image file (JPG, PNG, WEBP, HEIC/HEIF, JFIF, BMP, or TIFF).");
    return;
  }

  if (file.size > MAX_BYTES) {
    selectedFile = null;
    countBtn.disabled = true;
    previewImg.removeAttribute("src");
    resetPreviewNote();
    previewWrap.classList.remove("visible");
    showError("Image exceeds the 20 MB limit. Please choose a smaller file.");
    return;
  }

  selectedFile = file;
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }
  previewObjectUrl = URL.createObjectURL(file);
  resetPreviewNote();
  previewImg.style.display = "";
  previewImg.src = previewObjectUrl;
  fileNameEl.textContent = fileName;
  previewWrap.classList.add("visible");
  countBtn.disabled = false;
}

async function loadModelInfo() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) return;
    const data = await response.json();
    if (data && typeof data.model === "string" && data.model.trim()) {
      modelNameEl.textContent = data.model;
      modelCaptionEl.textContent = data.model;
    }
  } catch {
    // Keep default fallback label when backend is unreachable
  }
}

async function loadSamples() {
  try {
    const response = await fetch("/api/samples");
    if (!response.ok) return;
    const samples = await response.json();
    if (!Array.isArray(samples) || samples.length === 0) return;

    samplesList.innerHTML = "";
    for (const sample of samples) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.textContent = sample.label;
      btn.addEventListener("click", async () => {
        try {
          const imgRes = await fetch(sample.url);
          if (!imgRes.ok) {
            throw new Error("Could not load the sample image.");
          }
          const blob = await imgRes.blob();
          const filename = sample.url.split("/").pop() || `${sample.id}.jpg`;
          const sampleFile = new File([blob], filename, { type: blob.type || "image/jpeg" });
          setSelectedFile(sampleFile);
        } catch (err) {
          showError(err.message || "Failed to load sample image.");
        }
      });
      samplesList.appendChild(btn);
    }
  } catch {
    // Keep default message when backend is not running or samples folder is empty
  }
}

fileInput.addEventListener("change", (event) => {
  setSelectedFile(event.target.files[0]);
});

uploadBox.addEventListener("dragover", (event) => {
  event.preventDefault();
  uploadBox.classList.add("dragover");
});

uploadBox.addEventListener("dragleave", () => {
  uploadBox.classList.remove("dragover");
});

uploadBox.addEventListener("drop", (event) => {
  event.preventDefault();
  uploadBox.classList.remove("dragover");
  const file = event.dataTransfer.files[0];
  if (file) {
    setSelectedFile(file);
  }
});

function setResultView(mode) {
  const originalSource = serverOriginalImageUrl || previewObjectUrl;
  const showOriginal = mode === "original" && Boolean(originalSource);
  resultImg.src = showOriginal ? originalSource : annotatedImageUrl;
  resultImg.alt = showOriginal
    ? "Original uploaded traffic photo"
    : "Annotated image with detected vehicle bounding boxes";
  viewAnnotatedBtn.classList.toggle("active", !showOriginal);
  viewOriginalBtn.classList.toggle("active", showOriginal);
}

confSlider.addEventListener("input", () => {
  confValue.textContent = Number(confSlider.value).toFixed(2);
});

viewAnnotatedBtn.addEventListener("click", () => setResultView("annotated"));
viewOriginalBtn.addEventListener("click", () => setResultView("original"));

countBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  clearError();
  countBtn.disabled = true;
  countBtn.textContent = "Counting vehicles...";

  try {
    const formData = new FormData();
    formData.append("file", selectedFile);

    const conf = encodeURIComponent(confSlider.value);
    const countEndpoint = "/api/count";
    const response = await fetch(`${countEndpoint}?conf=${conf}`, {
      method: "POST",
      body: formData,
    });

    const rawText = await response.text();
    let data = {};
    if (rawText) {
      try {
        data = JSON.parse(rawText);
      } catch {
        if (!response.ok) {
          throw new Error(`Server error (${response.status}). Please try again.`);
        }
        throw new Error("Received an invalid response from the server.");
      }
    }

    if (!response.ok) {
      throw new Error(data.detail || `An error occurred while analyzing the image (${response.status}).`);
    }

    const counts = data.counts || {};
    carCountEl.textContent = counts.car ?? 0;
    containerTruckCountEl.textContent = counts.container_truck ?? 0;
    truckCountEl.textContent = counts.truck ?? 0;
    busCountEl.textContent = counts.bus ?? 0;
    totalCountEl.textContent = counts.total ?? 0;
    inferenceBadge.textContent = `Processed in ${data.inference_ms ?? 0} ms`;
    annotatedImageUrl = data.annotated_image || "";
    serverOriginalImageUrl = data.original_image || "";
    setResultView("annotated");
    resultsSection.classList.add("visible");
  } catch (err) {
    showError(err.message || "Could not connect to the server.");
  } finally {
    countBtn.disabled = false;
    countBtn.textContent = DEFAULT_BTN_TEXT;
  }
});

loadModelInfo();
loadSamples();
