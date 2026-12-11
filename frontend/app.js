/**
 * Single-screen UI logic connecting to the FastAPI backend.
 * Owner: Nguyen Khoi (branch feat/frontend-ui)
 */

const fileInput = document.getElementById("file-input");
const uploadBox = document.getElementById("upload-box");
const samplesList = document.getElementById("samples-list");
const previewWrap = document.getElementById("preview-wrap");
const previewImg = document.getElementById("preview-img");
const fileNameEl = document.getElementById("file-name");
const countBtn = document.getElementById("count-btn");
const errorAlert = document.getElementById("error-alert");
const resultsSection = document.getElementById("results");
const inferenceBadge = document.getElementById("inference-badge");
const carCountEl = document.getElementById("car-count");
const motorcycleCountEl = document.getElementById("motorcycle-count");
const heavyCountEl = document.getElementById("heavy-count");
const totalCountEl = document.getElementById("total-count");
const resultImg = document.getElementById("result-img");
const confSlider = document.getElementById("conf-slider");
const confValue = document.getElementById("conf-value");
const viewAnnotatedBtn = document.getElementById("view-annotated-btn");
const viewOriginalBtn = document.getElementById("view-original-btn");

const DEFAULT_BTN_TEXT = "Count Vehicles";
const MAX_BYTES = 10 * 1024 * 1024;

let selectedFile = null;
let previewObjectUrl = null;
let annotatedImageUrl = "";

function showError(message) {
  errorAlert.textContent = message;
  errorAlert.classList.add("visible");
}

function clearError() {
  errorAlert.textContent = "";
  errorAlert.classList.remove("visible");
}

function setSelectedFile(file) {
  clearError();
  resultsSection.classList.remove("visible");

  if (!file) {
    selectedFile = null;
    countBtn.disabled = true;
    previewWrap.classList.remove("visible");
    return;
  }

  if (!file.type.startsWith("image/")) {
    selectedFile = null;
    countBtn.disabled = true;
    previewWrap.classList.remove("visible");
    showError("Please select a valid image file (JPG, PNG, or WEBP).");
    return;
  }

  if (file.size > MAX_BYTES) {
    selectedFile = null;
    countBtn.disabled = true;
    previewWrap.classList.remove("visible");
    showError("Image exceeds the 10 MB limit. Please choose a smaller file.");
    return;
  }

  selectedFile = file;
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }
  previewObjectUrl = URL.createObjectURL(file);
  previewImg.src = previewObjectUrl;
  fileNameEl.textContent = file.name;
  previewWrap.classList.add("visible");
  countBtn.disabled = false;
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
  const showOriginal = mode === "original" && Boolean(previewObjectUrl);
  resultImg.src = showOriginal ? previewObjectUrl : annotatedImageUrl;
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

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "An error occurred while analyzing the image.");
    }

    const counts = data.counts || {};
    carCountEl.textContent = counts.car ?? 0;
    motorcycleCountEl.textContent = counts.motorcycle ?? 0;
    heavyCountEl.textContent = counts.heavy_vehicle ?? 0;
    totalCountEl.textContent = counts.total ?? 0;
    inferenceBadge.textContent = `Processed in ${data.inference_ms ?? 0} ms`;
    annotatedImageUrl = data.annotated_image || "";
    setResultView("annotated");
    resultsSection.classList.add("visible");
  } catch (err) {
    showError(err.message || "Could not connect to the server.");
  } finally {
    countBtn.disabled = false;
    countBtn.textContent = DEFAULT_BTN_TEXT;
  }
});

loadSamples();
