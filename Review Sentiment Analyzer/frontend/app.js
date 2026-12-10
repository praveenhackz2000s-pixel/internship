import {
  fetchHealth,
  fetchModelInfo,
  getApiBaseUrl,
  predictBatchCsv,
  predictBatchReviews,
  predictSingleReview,
} from "./api.js";

const MAX_CHARS = 10000;

const SENTIMENT_META = {
  Positive: { key: "positive", emoji: "😊", label: "Positive" },
  Negative: { key: "negative", emoji: "😠", label: "Negative" },
  Neutral: { key: "neutral", emoji: "😐", label: "Neutral" },
};

let latestCsvBlobText = null;
let latestCsvFilename = "sentiment_predictions.csv";

function formatPercent(prob) {
  return `${(Number(prob) * 100).toFixed(1)}%`;
}

function createSentimentBadge(sentiment, compact = false) {
  const meta = SENTIMENT_META[sentiment] || { key: "neutral", emoji: "😐", label: sentiment || "Unknown" };
  const span = document.createElement("span");
  span.className = `sentiment-badge sentiment-${meta.key}${compact ? " sm" : ""}`;
  span.textContent = `${meta.emoji} ${meta.label}`;
  return span;
}

function showError(element, message) {
  element.textContent = message;
  element.classList.remove("hidden");
}

function clearError(element) {
  element.textContent = "";
  element.classList.add("hidden");
}

/* ---------- Health & Swagger Links ---------- */

async function loadHealthStatus() {
  const pill = document.getElementById("healthPill");
  const text = document.getElementById("healthText");
  const docsLinks = document.querySelectorAll("[data-docs-link]");
  const baseUrl = getApiBaseUrl();
  docsLinks.forEach((el) => {
    el.href = `${baseUrl}/docs`;
  });

  try {
    const { ok, data } = await fetchHealth();
    pill.classList.remove("healthy", "unhealthy");
    if (ok && data.status === "healthy") {
      pill.classList.add("healthy");
      text.textContent = "API Healthy";
    } else {
      pill.classList.add("unhealthy");
      text.textContent = "Model Unavailable";
    }
  } catch {
    pill.classList.remove("healthy");
    pill.classList.add("unhealthy");
    text.textContent = "API Offline";
  }
}

/* ---------- Single Review Prediction ---------- */

function updateCharCounter() {
  const input = document.getElementById("reviewInput");
  const counter = document.getElementById("charCounter");
  const len = input.value.length;
  counter.textContent = `${len.toLocaleString()} / ${MAX_CHARS.toLocaleString()} characters`;
  counter.classList.remove("limit-near", "limit-over");
  if (len > MAX_CHARS) {
    counter.classList.add("limit-over");
  } else if (len > MAX_CHARS * 0.85) {
    counter.classList.add("limit-near");
  }
}

function renderSingleResult(result) {
  const emptyState = document.getElementById("singleEmptyState");
  const panel = document.getElementById("singleResultPanel");
  const badgeHost = document.getElementById("singleBadgeHost");
  const confValue = document.getElementById("singleConfidenceValue");
  const probList = document.getElementById("singleProbList");

  emptyState.classList.add("hidden");
  panel.classList.remove("hidden");

  badgeHost.innerHTML = "";
  badgeHost.appendChild(createSentimentBadge(result.sentiment));
  confValue.textContent = formatPercent(result.confidence);

  const probs = result.probabilities || {};
  const entries = [
    { name: "Positive", key: "positive", value: Number(probs.positive ?? 0) },
    { name: "Neutral", key: "neutral", value: Number(probs.neutral ?? 0) },
    { name: "Negative", key: "negative", value: Number(probs.negative ?? 0) },
  ];

  const topKey = entries.reduce((best, cur) => (cur.value > best.value ? cur : best), entries[0]).key;

  probList.innerHTML = "";
  entries.forEach((entry) => {
    const meta = SENTIMENT_META[entry.name];
    const row = document.createElement("div");
    row.className = `prob-row${entry.key === topKey ? ` top-class ${entry.key}` : ""}`;

    const labelRow = document.createElement("div");
    labelRow.className = "prob-label-row";

    const nameSpan = document.createElement("span");
    nameSpan.textContent = `${meta.emoji} ${meta.label}${entry.key === topKey ? " (Predicted)" : ""}`;

    const pctSpan = document.createElement("span");
    pctSpan.textContent = formatPercent(entry.value);

    labelRow.append(nameSpan, pctSpan);

    const track = document.createElement("div");
    track.className = "prob-track";

    const fill = document.createElement("div");
    fill.className = `prob-fill ${entry.key}`;
    fill.style.width = `${Math.max(0, Math.min(100, entry.value * 100)).toFixed(2)}%`;

    track.appendChild(fill);
    row.append(labelRow, track);
    probList.appendChild(row);
  });
}

async function handleSingleAnalyze(event) {
  event.preventDefault();
  const input = document.getElementById("reviewInput");
  const errorBox = document.getElementById("singleError");
  const submitBtn = document.getElementById("analyzeBtn");
  const btnText = document.getElementById("analyzeBtnText");
  const btnSpinner = document.getElementById("analyzeSpinner");

  clearError(errorBox);
  const review = input.value;

  if (!review.trim()) {
    showError(errorBox, "Please enter a customer review before analyzing.");
    return;
  }
  if (review.length > MAX_CHARS) {
    showError(errorBox, `Review exceeds maximum length of ${MAX_CHARS.toLocaleString()} characters.`);
    return;
  }

  submitBtn.disabled = true;
  btnSpinner.classList.remove("hidden");
  btnText.textContent = "Analyzing...";

  try {
    const result = await predictSingleReview(review);
    renderSingleResult(result);
  } catch (err) {
    showError(errorBox, err.message || "Failed to analyze review. Check that the API server is running.");
  } finally {
    submitBtn.disabled = false;
    btnSpinner.classList.add("hidden");
    btnText.textContent = "Analyze Review";
  }
}

/* ---------- CSV Parsing & Batch Rendering ---------- */

function parseCsvRows(csvText) {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < csvText.length; i += 1) {
    const ch = csvText[i];
    const next = csvText[i + 1];

    if (inQuotes) {
      if (ch === '"' && next === '"') {
        field += '"';
        i += 1;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r" && next === "\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
      i += 1;
    } else if (ch === "\n" || ch === "\r") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }

  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }

  if (rows.length === 0) {
    return [];
  }

  const headers = rows[0].map((h) => h.trim());
  return rows.slice(1).filter((r) => r.some((cell) => cell !== "")).map((r) => {
    const obj = {};
    headers.forEach((h, idx) => {
      obj[h] = r[idx] ?? "";
    });
    return obj;
  });
}

function renderBatchSummaryAndTable(items, showDownloadBtn) {
  const emptyState = document.getElementById("batchEmptyState");
  const resultsWrap = document.getElementById("batchResults");
  const downloadBtn = document.getElementById("downloadCsvBtn");

  emptyState.classList.add("hidden");
  resultsWrap.classList.remove("hidden");
  downloadBtn.classList.toggle("hidden", !showDownloadBtn);

  const counts = { Positive: 0, Neutral: 0, Negative: 0 };
  items.forEach((item) => {
    if (counts[item.sentiment] !== undefined) {
      counts[item.sentiment] += 1;
    }
  });

  const total = items.length;
  document.getElementById("batchTotalCount").textContent = String(total);
  document.getElementById("batchPositiveCount").textContent = String(counts.Positive);
  document.getElementById("batchNeutralCount").textContent = String(counts.Neutral);
  document.getElementById("batchNegativeCount").textContent = String(counts.Negative);

  const pct = (count) => (total > 0 ? `${((count / total) * 100).toFixed(1)}%` : "0%");
  document.getElementById("segPositive").style.width = pct(counts.Positive);
  document.getElementById("segNeutral").style.width = pct(counts.Neutral);
  document.getElementById("segNegative").style.width = pct(counts.Negative);

  const tbody = document.getElementById("batchPreviewBody");
  tbody.innerHTML = "";
  const previewLimit = 50;
  items.slice(0, previewLimit).forEach((item, idx) => {
    const tr = document.createElement("tr");

    const tdIdx = document.createElement("td");
    tdIdx.textContent = String(idx + 1);

    const tdText = document.createElement("td");
    tdText.className = "review-cell";
    tdText.textContent = item.review || "—";

    const tdSent = document.createElement("td");
    if (item.sentiment && SENTIMENT_META[item.sentiment]) {
      tdSent.appendChild(createSentimentBadge(item.sentiment, true));
    } else {
      tdSent.textContent = "Empty / Skipped";
    }

    const tdConf = document.createElement("td");
    tdConf.textContent =
      item.confidence !== null && item.confidence !== undefined && item.confidence !== ""
        ? formatPercent(item.confidence)
        : "—";

    tr.append(tdIdx, tdText, tdSent, tdConf);
    tbody.appendChild(tr);
  });

  const previewNote = document.getElementById("batchPreviewNote");
  previewNote.textContent =
    items.length > previewLimit
      ? `Showing first ${previewLimit} of ${items.length} rows. Download the CSV for full results.`
      : `Showing all ${items.length} processed rows.`;
}

async function handleCsvFile(file) {
  const errorBox = document.getElementById("batchError");
  const statusBox = document.getElementById("batchLoading");
  clearError(errorBox);

  if (!file) {
    return;
  }
  if (!file.name.toLowerCase().endsWith(".csv")) {
    showError(errorBox, "Please select a valid .csv file containing a 'text' column.");
    return;
  }

  document.getElementById("selectedFileName").textContent = `Selected: ${file.name}`;
  statusBox.classList.remove("hidden");

  try {
    const csvText = await predictBatchCsv(file);
    latestCsvBlobText = csvText;
    latestCsvFilename = `predicted_${file.name}`;

    const parsed = parseCsvRows(csvText);
    const normalized = parsed.map((row) => ({
      review: row.text ?? "",
      sentiment: row.predicted_sentiment ?? "",
      confidence: row.confidence ?? "",
    }));
    renderBatchSummaryAndTable(normalized, true);
  } catch (err) {
    latestCsvBlobText = null;
    showError(errorBox, err.message || "Failed to process CSV file.");
  } finally {
    statusBox.classList.add("hidden");
  }
}

async function handleMultiLineBatch() {
  const errorBox = document.getElementById("batchError");
  const statusBox = document.getElementById("batchLoading");
  const textarea = document.getElementById("batchTextInput");

  clearError(errorBox);
  const lines = textarea.value
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  if (lines.length === 0) {
    showError(errorBox, "Please enter at least one non-empty review (one per line).");
    return;
  }

  statusBox.classList.remove("hidden");
  try {
    const data = await predictBatchReviews(lines);
    latestCsvBlobText = null;
    renderBatchSummaryAndTable(data.predictions || [], false);
  } catch (err) {
    showError(errorBox, err.message || "Failed to process batch reviews.");
  } finally {
    statusBox.classList.add("hidden");
  }
}

function downloadLatestCsv() {
  if (!latestCsvBlobText) {
    return;
  }
  const blob = new Blob([latestCsvBlobText], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = latestCsvFilename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

/* ---------- Model Information ---------- */

async function loadModelInformation() {
  const errorBox = document.getElementById("modelInfoError");
  const content = document.getElementById("modelInfoContent");
  clearError(errorBox);

  try {
    const info = await fetchModelInfo();
    document.getElementById("infoModelName").textContent = info.model_name || "—";
    document.getElementById("infoVocabSize").textContent =
      info.vocab_size !== null && info.vocab_size !== undefined
        ? info.vocab_size.toLocaleString()
        : "—";

    const val = info.validation_metrics || {};
    const test = info.test_metrics || {};
    document.getElementById("infoValAccuracy").textContent =
      val.accuracy !== undefined ? formatPercent(val.accuracy) : "—";
    document.getElementById("infoValMacroF1").textContent =
      val.macro_f1 !== undefined ? Number(val.macro_f1).toFixed(4) : "—";
    document.getElementById("infoTestAccuracy").textContent =
      test.accuracy !== undefined ? formatPercent(test.accuracy) : "—";
    document.getElementById("infoTestMacroF1").textContent =
      test.macro_f1 !== undefined ? Number(test.macro_f1).toFixed(4) : "—";

    const classesHost = document.getElementById("infoClassesHost");
    classesHost.innerHTML = "";
    (info.supported_classes || []).forEach((clsName) => {
      classesHost.appendChild(createSentimentBadge(clsName, true));
    });

    // Per-class test metrics table
    const perClassBody = document.getElementById("perClassMetricsBody");
    perClassBody.innerHTML = "";
    const perClass = test.per_class || {};
    (info.supported_classes || []).forEach((clsName) => {
      const rowData = perClass[clsName];
      if (!rowData) {
        return;
      }
      const tr = document.createElement("tr");
      const tdName = document.createElement("td");
      tdName.appendChild(createSentimentBadge(clsName, true));
      const tdP = document.createElement("td");
      tdP.textContent = Number(rowData.precision).toFixed(4);
      const tdR = document.createElement("td");
      tdR.textContent = Number(rowData.recall).toFixed(4);
      const tdF1 = document.createElement("td");
      tdF1.textContent = Number(rowData.f1_score).toFixed(4);
      const tdSup = document.createElement("td");
      tdSup.textContent = String(rowData.support);
      tr.append(tdName, tdP, tdR, tdF1, tdSup);
      perClassBody.appendChild(tr);
    });

    // Test confusion matrix
    const cmBody = document.getElementById("confusionMatrixBody");
    cmBody.innerHTML = "";
    const cm = test.confusion_matrix || [];
    const labels = info.supported_classes || ["Negative", "Neutral", "Positive"];
    cm.forEach((rowVals, idx) => {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.textContent = `Actual ${labels[idx] || idx}`;
      tr.appendChild(th);
      rowVals.forEach((valCell) => {
        const td = document.createElement("td");
        td.textContent = String(valCell);
        tr.appendChild(td);
      });
      cmBody.appendChild(tr);
    });

    content.classList.remove("hidden");
  } catch (err) {
    showError(errorBox, err.message || "Unable to load model metrics from /model-info.");
  }
}

/* ---------- Event Wiring ---------- */

function setupBatchTabs() {
  const tabCsv = document.getElementById("tabCsvBtn");
  const tabText = document.getElementById("tabTextBtn");
  const panelCsv = document.getElementById("panelCsvUpload");
  const panelText = document.getElementById("panelTextBatch");

  tabCsv.addEventListener("click", () => {
    tabCsv.classList.add("active");
    tabText.classList.remove("active");
    panelCsv.classList.remove("hidden");
    panelText.classList.add("hidden");
  });

  tabText.addEventListener("click", () => {
    tabText.classList.add("active");
    tabCsv.classList.remove("active");
    panelText.classList.remove("hidden");
    panelCsv.classList.add("hidden");
  });
}

function setupDropzone() {
  const dropzone = document.getElementById("csvDropzone");
  const fileInput = document.getElementById("csvFileInput");

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handleCsvFile(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer?.files && e.dataTransfer.files[0]) {
      handleCsvFile(e.dataTransfer.files[0]);
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  const reviewInput = document.getElementById("reviewInput");
  reviewInput.addEventListener("input", updateCharCounter);
  updateCharCounter();

  document.getElementById("singleReviewForm").addEventListener("submit", handleSingleAnalyze);
  document.getElementById("clearSingleBtn").addEventListener("click", () => {
    reviewInput.value = "";
    updateCharCounter();
    clearError(document.getElementById("singleError"));
    document.getElementById("singleResultPanel").classList.add("hidden");
    document.getElementById("singleEmptyState").classList.remove("hidden");
  });

  document.querySelectorAll("[data-sample-review]").forEach((btn) => {
    btn.addEventListener("click", () => {
      reviewInput.value = btn.getAttribute("data-sample-review") || "";
      updateCharCounter();
      clearError(document.getElementById("singleError"));
    });
  });

  setupBatchTabs();
  setupDropzone();
  document.getElementById("analyzeBatchTextBtn").addEventListener("click", handleMultiLineBatch);
  document.getElementById("downloadCsvBtn").addEventListener("click", downloadLatestCsv);

  loadHealthStatus();
  loadModelInformation();
});
