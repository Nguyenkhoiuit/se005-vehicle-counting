/**
 * Single-screen UI logic connecting to the FastAPI backend.
 * Supports Image & short Video modes plus model switching.
 */

const tabImageBtn = document.getElementById("tab-image");
const tabVideoBtn = document.getElementById("tab-video");
const samplesSection = document.getElementById("samples-section");
const samplesList = document.getElementById("samples-list");

const fileInput = document.getElementById("file-input");
const uploadBox = document.getElementById("upload-box");
const uploadTitle = document.getElementById("upload-title");
const uploadHint = document.getElementById("upload-hint");

const previewWrap = document.getElementById("preview-wrap");
const previewImg = document.getElementById("preview-img");
const previewVideo = document.getElementById("preview-video");
const previewNote = document.getElementById("preview-note");
const fileNameEl = document.getElementById("file-name");

const modelSelect = document.getElementById("model-select");
const modelNameEl = document.getElementById("model-name");
const modelCaptionEl = document.getElementById("model-caption");
const classCaptionEl = document.getElementById("class-caption");
const confSlider = document.getElementById("conf-slider");
const confValue = document.getElementById("conf-value");
const countBtn = document.getElementById("count-btn");
const errorAlert = document.getElementById("error-alert");

const resultsSection = document.getElementById("results");
const inferenceBadge = document.getElementById("inference-badge");
const carCardEl = document.getElementById("card-car");
const containerTruckCardEl = document.getElementById("card-container-truck");
const truckCardEl = document.getElementById("card-truck");
const busCardEl = document.getElementById("card-bus");
const motorcycleCardEl = document.getElementById("card-motorcycle");

const carCountEl = document.getElementById("car-count");
const containerTruckCountEl = document.getElementById("container-truck-count");
const truckCountEl = document.getElementById("truck-count");
const busCountEl = document.getElementById("bus-count");
const motorcycleCountEl = document.getElementById("motorcycle-count");
const totalCountEl = document.getElementById("total-count");

const viewToggle = document.getElementById("view-toggle");
const viewAnnotatedBtn = document.getElementById("view-annotated-btn");
const viewOriginalBtn = document.getElementById("view-original-btn");
const resultImg = document.getElementById("result-img");
const resultVideo = document.getElementById("result-video");

const IMAGE_BTN_TEXT = "Count Vehicles";
const VIDEO_BTN_TEXT = "Count Vehicles in Video";
const MAX_IMAGE_BYTES = 20 * 1024 * 1024;
const MAX_VIDEO_BYTES = 50 * 1024 * 1024;
const MAX_VIDEO_SECONDS = 30.5;

const IMAGE_ACCEPT = "image/*,.heic,.heif,.jfif,.bmp,.tif,.tiff";
const VIDEO_ACCEPT = "video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm";

const ALLOWED_IMAGE_EXT = /\.(jpe?g|jfif|png|webp|heic|heif|bmp|tiff?)$/i;
const ALLOWED_IMAGE_MIME = new Set([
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

const ALLOWED_VIDEO_EXT = /\.(mp4|mov|webm)$/i;
const ALLOWED_VIDEO_MIME = new Set([
  "video/mp4",
  "video/quicktime",
  "video/webm",
]);

const DEFAULT_FINETUNED_CLASSES = ["car", "container_truck", "truck", "bus"];
const DEFAULT_PRETRAINED_CLASSES = ["car", "motorcycle", "truck", "bus"];
const CLASS_DISPLAY_LABELS = {
  car: "car",
  container_truck: "container truck",
  truck: "truck",
  bus: "bus",
  motorcycle: "motorcycle",
};

let activeMode = "image";
let selectedFile = null;
let previewObjectUrl = null;
let annotatedImageUrl = "";
let serverOriginalImageUrl = "";
let annotatedVideoUrl = "";
let modelsCatalog = [
  {
    id: "finetuned",
    label: "yolo26l (fine-tuned)",
    classes: DEFAULT_FINETUNED_CLASSES,
  },
];

function getSelectedModelEntry() {
  const chosenId = modelSelect.value || "finetuned";
  return (
    modelsCatalog.find((entry) => entry.id === chosenId) ||
    modelsCatalog[0]
  );
}

function formatClassesCaption(classes) {
  if (!Array.isArray(classes) || classes.length === 0) {
    return "4 classes: car, container truck, truck, bus";
  }
  const names = classes.map((cls) => CLASS_DISPLAY_LABELS[cls] || cls);
  return `${names.length} classes: ${names.join(", ")}`;
}

function syncModelLabels() {
  const model = getSelectedModelEntry();
  if (!model) return;
  modelNameEl.textContent = model.label;
  modelCaptionEl.textContent = model.label;
  classCaptionEl.textContent = formatClassesCaption(model.classes);
}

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

function clearResults() {
  resultsSection.classList.remove("visible");
  annotatedImageUrl = "";
  serverOriginalImageUrl = "";
  annotatedVideoUrl = "";
  resultImg.removeAttribute("src");
  resultImg.style.display = "none";
  resultVideo.pause();
  resultVideo.removeAttribute("src");
  resultVideo.load();
  resultVideo.style.display = "none";
}

function setCardValue(cardEl, valueEl, rawValue, isSupported) {
  if (!isSupported || rawValue === null || rawValue === undefined) {
    valueEl.textContent = "N/A";
    cardEl.classList.add("is-na");
    return;
  }
  valueEl.textContent = rawValue;
  cardEl.classList.remove("is-na");
}

function getActionButtonText() {
  return activeMode === "video" ? VIDEO_BTN_TEXT : IMAGE_BTN_TEXT;
}

previewImg.addEventListener("load", () => {
  if (!selectedFile || activeMode !== "image") return;
  previewImg.style.display = "";
  resetPreviewNote();
});

previewImg.addEventListener("error", () => {
  if (!selectedFile || activeMode !== "image") return;
  previewImg.style.display = "none";
  previewNote.textContent =
    "Browser cannot preview this format directly (e.g., HEIC/TIFF). Click Count Vehicles to analyze and view it.";
  previewNote.classList.add("visible");
});

previewVideo.addEventListener("loadedmetadata", () => {
  if (!selectedFile || activeMode !== "video") return;
  if (
    Number.isFinite(previewVideo.duration) &&
    previewVideo.duration > MAX_VIDEO_SECONDS
  ) {
    countBtn.disabled = true;
    showError(
      `Video is ${previewVideo.duration.toFixed(1)}s long. Please upload a clip of 30 seconds or less.`
    );
  } else {
    clearError();
    countBtn.disabled = false;
  }
});

previewVideo.addEventListener("error", () => {
  if (!selectedFile || activeMode !== "video") return;
  previewVideo.style.display = "none";
  previewNote.textContent =
    "Browser could not preview this video codec directly. You can still submit it if it is MP4, MOV, or WEBM (max 30s, 50 MB).";
  previewNote.classList.add("visible");
});

function setSelectedFile(file) {
  clearError();
  clearResults();

  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = null;
  }

  previewImg.removeAttribute("src");
  previewImg.style.display = "none";
  previewVideo.pause();
  previewVideo.removeAttribute("src");
  previewVideo.load();
  previewVideo.style.display = "none";
  resetPreviewNote();

  if (!file) {
    selectedFile = null;
    countBtn.disabled = true;
    fileInput.value = "";
    previewWrap.classList.remove("visible");
    return;
  }

  const fileName = file.name || "";
  const fileType = (file.type || "").toLowerCase();
  const hasExtension = /\.[^.]+$/.test(fileName);

  if (activeMode === "image") {
    const hasAllowedExt = ALLOWED_IMAGE_EXT.test(fileName);
    const hasAllowedMime = ALLOWED_IMAGE_MIME.has(fileType);
    if ((hasExtension && !hasAllowedExt) || (!hasAllowedExt && !hasAllowedMime)) {
      selectedFile = null;
      countBtn.disabled = true;
      previewWrap.classList.remove("visible");
      showError("Please select a valid image file (JPG, PNG, WEBP, HEIC/HEIF, JFIF, BMP, or TIFF).");
      return;
    }
    if (file.size > MAX_IMAGE_BYTES) {
      selectedFile = null;
      countBtn.disabled = true;
      previewWrap.classList.remove("visible");
      showError("Image exceeds the 20 MB limit. Please choose a smaller file.");
      return;
    }
  } else {
    const hasAllowedExt = ALLOWED_VIDEO_EXT.test(fileName);
    const hasAllowedMime = ALLOWED_VIDEO_MIME.has(fileType);
    if ((hasExtension && !hasAllowedExt) || (!hasAllowedExt && !hasAllowedMime)) {
      selectedFile = null;
      countBtn.disabled = true;
      previewWrap.classList.remove("visible");
      showError("Please select a valid video file (MP4, MOV, or WEBM).");
      return;
    }
    if (file.size > MAX_VIDEO_BYTES) {
      selectedFile = null;
      countBtn.disabled = true;
      previewWrap.classList.remove("visible");
      showError("Video exceeds the 50 MB limit. Please choose a shorter or smaller clip.");
      return;
    }
  }

  selectedFile = file;
  previewObjectUrl = URL.createObjectURL(file);
  fileNameEl.textContent = fileName;
  previewWrap.classList.add("visible");
  countBtn.disabled = false;

  if (activeMode === "image") {
    previewImg.style.display = "";
    previewImg.src = previewObjectUrl;
  } else {
    previewVideo.style.display = "block";
    previewVideo.src = previewObjectUrl;
  }
}

function setMode(mode) {
  if (mode === activeMode) return;
  activeMode = mode;

  const isVideo = mode === "video";
  tabImageBtn.classList.toggle("active", !isVideo);
  tabImageBtn.setAttribute("aria-selected", String(!isVideo));
  tabVideoBtn.classList.toggle("active", isVideo);
  tabVideoBtn.setAttribute("aria-selected", String(isVideo));

  samplesSection.classList.toggle("hidden", isVideo);
  fileInput.accept = isVideo ? VIDEO_ACCEPT : IMAGE_ACCEPT;
  uploadTitle.textContent = isVideo
    ? "Select a short traffic video or drag and drop here"
    : "Select a traffic photo or drag and drop here";
  uploadHint.textContent = isVideo
    ? "Supports MP4, MOV, WEBM (max 30 seconds, 50 MB)"
    : "Supports JPG, PNG, WEBP, HEIC/HEIF, JFIF, BMP, TIFF (max 20 MB)";
  countBtn.textContent = getActionButtonText();

  setSelectedFile(null);
}

function populateModelSelect(entries) {
  modelsCatalog = entries;
  modelSelect.innerHTML = "";
  for (const entry of entries) {
    const option = document.createElement("option");
    option.value = entry.id;
    option.textContent = entry.label;
    modelSelect.appendChild(option);
  }
  modelSelect.disabled = entries.length <= 1;
  syncModelLabels();
}

async function loadModelInfo() {
  let healthModelLabel = "yolo26l (fine-tuned)";
  try {
    const healthRes = await fetch("/api/health");
    if (healthRes.ok) {
      const healthData = await healthRes.json();
      if (healthData && typeof healthData.model === "string" && healthData.model.trim()) {
        healthModelLabel = healthData.model.trim();
      }
    }
  } catch {
    // Keep default fallback label when backend is unreachable
  }

  try {
    const modelsRes = await fetch("/api/models");
    if (modelsRes.ok) {
      const payload = await modelsRes.json();
      const rawList = Array.isArray(payload) ? payload : payload.models;
      if (Array.isArray(rawList) && rawList.length > 0) {
        const normalized = rawList
          .map((item) => {
            if (!item || typeof item !== "object") return null;
            const id = item.key || item.model || item.id;
            if (!id) return null;
            const rawClasses = Array.isArray(item.supported_classes)
              ? item.supported_classes
              : item.classes;
            return {
              id: String(id),
              label: String(item.model_name || item.label || item.name || id),
              classes: Array.isArray(rawClasses)
                ? rawClasses
                : id === "pretrained"
                  ? DEFAULT_PRETRAINED_CLASSES
                  : DEFAULT_FINETUNED_CLASSES,
            };
          })
          .filter(Boolean);
        if (normalized.length > 0) {
          populateModelSelect(normalized);
          return;
        }
      }
    }
  } catch {
    // Fall back to /api/health model when /api/models is unavailable
  }

  populateModelSelect([
    {
      id: "finetuned",
      label: healthModelLabel,
      classes: DEFAULT_FINETUNED_CLASSES,
    },
  ]);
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
          if (activeMode !== "image") {
            setMode("image");
          }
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

tabImageBtn.addEventListener("click", () => setMode("image"));
tabVideoBtn.addEventListener("click", () => setMode("video"));

modelSelect.addEventListener("change", () => {
  syncModelLabels();
  clearResults();
});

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
  if (activeMode === "video" && annotatedVideoUrl) {
    const showVideo = mode === "annotated";
    resultVideo.style.display = showVideo ? "block" : "none";
    resultImg.style.display = showVideo ? "none" : "";
    if (!showVideo && annotatedImageUrl) {
      resultImg.src = annotatedImageUrl;
      resultImg.alt = "Sample annotated frame from video";
    }
    viewAnnotatedBtn.textContent = "Tracked Video";
    viewOriginalBtn.textContent = "Key Frame";
    viewAnnotatedBtn.classList.toggle("active", showVideo);
    viewOriginalBtn.classList.toggle("active", !showVideo);
    return;
  }

  viewAnnotatedBtn.textContent = "Annotated";
  viewOriginalBtn.textContent = "Original";
  resultVideo.pause();
  resultVideo.style.display = "none";

  const originalSource = serverOriginalImageUrl || previewObjectUrl;
  const showOriginal = activeMode === "image" && mode === "original" && Boolean(originalSource);
  resultImg.style.display = annotatedImageUrl || originalSource ? "" : "none";
  resultImg.src = showOriginal ? originalSource : annotatedImageUrl;
  resultImg.alt = showOriginal
    ? "Original uploaded traffic photo"
    : "Annotated frame with detected vehicle bounding boxes";
  viewAnnotatedBtn.classList.toggle("active", !showOriginal);
  viewOriginalBtn.classList.toggle("active", showOriginal);
}

confSlider.addEventListener("input", () => {
  confValue.textContent = Number(confSlider.value).toFixed(2);
});

viewAnnotatedBtn.addEventListener("click", () => setResultView("annotated"));
viewOriginalBtn.addEventListener("click", () => setResultView("original"));

function renderCounts(data) {
  const counts = data.counts || {};
  const selectedModel = getSelectedModelEntry();
  const supportedList = Array.isArray(data.supported_classes)
    ? data.supported_classes
    : selectedModel.classes;
  const supported = new Set(supportedList);

  setCardValue(carCardEl, carCountEl, counts.car, supported.has("car"));
  setCardValue(
    containerTruckCardEl,
    containerTruckCountEl,
    counts.container_truck,
    supported.has("container_truck")
  );
  setCardValue(truckCardEl, truckCountEl, counts.truck, supported.has("truck"));
  setCardValue(busCardEl, busCountEl, counts.bus, supported.has("bus"));
  setCardValue(
    motorcycleCardEl,
    motorcycleCountEl,
    counts.motorcycle,
    supported.has("motorcycle")
  );
  totalCountEl.textContent = counts.total ?? 0;

  if (typeof data.model_name === "string" && data.model_name.trim()) {
    modelCaptionEl.textContent = data.model_name.trim();
  } else {
    modelCaptionEl.textContent = selectedModel.label;
  }
  classCaptionEl.textContent = formatClassesCaption(supportedList);
}

countBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  clearError();
  countBtn.disabled = true;
  countBtn.textContent =
    activeMode === "video"
      ? "Tracking vehicles in video (please wait)..."
      : "Counting vehicles...";

  try {
    const formData = new FormData();
    formData.append("file", selectedFile);

    const conf = encodeURIComponent(confSlider.value);
    const model = encodeURIComponent(modelSelect.value || "finetuned");
    const imageEndpoint = "/api/count";
    const videoEndpoint = "/api/count-video";
    const endpoint = activeMode === "video" ? videoEndpoint : imageEndpoint;

    const response = await fetch(`${endpoint}?conf=${conf}&model=${model}`, {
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
      throw new Error(
        data.detail || `An error occurred while analyzing the ${activeMode} (${response.status}).`
      );
    }

    renderCounts(data);

    if (activeMode === "video") {
      const parts = [`Processed in ${data.inference_ms ?? 0} ms`];
      if (typeof data.duration_sec === "number") {
        parts.push(`${data.duration_sec.toFixed(1)}s`);
      }
      if (typeof data.frames_processed === "number") {
        parts.push(`${data.frames_processed} frames`);
      }
      inferenceBadge.textContent = parts.join(" · ");

      annotatedImageUrl = data.preview_image || data.annotated_image || "";
      serverOriginalImageUrl = "";
      annotatedVideoUrl = data.annotated_video || "";

      if (annotatedVideoUrl) {
        resultVideo.src = annotatedVideoUrl;
        viewToggle.classList.remove("hidden");
      } else {
        resultVideo.removeAttribute("src");
        resultVideo.load();
        viewToggle.classList.add("hidden");
      }
      setResultView("annotated");
    } else {
      inferenceBadge.textContent = `Processed in ${data.inference_ms ?? 0} ms`;
      annotatedImageUrl = data.annotated_image || "";
      serverOriginalImageUrl = data.original_image || "";
      annotatedVideoUrl = "";
      viewToggle.classList.remove("hidden");
      setResultView("annotated");
    }

    resultsSection.classList.add("visible");
  } catch (err) {
    showError(err.message || "Could not connect to the server.");
  } finally {
    countBtn.disabled = false;
    countBtn.textContent = getActionButtonText();
  }
});

loadModelInfo();
loadSamples();
