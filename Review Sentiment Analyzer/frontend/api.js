/**
 * API communication layer for the Customer Review Sentiment Analysis backend.
 */

const DEFAULT_API_BASE = "http://127.0.0.1:8000";

export function getApiBaseUrl() {
  if (
    window.location.protocol.startsWith("http") &&
    (window.location.port === "8000" || window.location.hostname === "127.0.0.1" && window.location.port === "8000")
  ) {
    return window.location.origin;
  }
  return DEFAULT_API_BASE;
}

async function parseErrorDetail(response) {
  try {
    const data = await response.json();
    if (typeof data.detail === "string") {
      return data.detail;
    }
    if (Array.isArray(data.detail) && data.detail.length > 0) {
      return data.detail.map((item) => item.msg || JSON.stringify(item)).join("; ");
    }
    if (data.error) {
      return data.error;
    }
  } catch {
    // Fallback to HTTP status text when body is not JSON
  }
  return `Request failed with HTTP ${response.status} (${response.statusText || "Error"})`;
}

export async function fetchHealth() {
  const response = await fetch(`${getApiBaseUrl()}/health`);
  const data = await response.json();
  return { ok: response.ok, status: response.status, data };
}

export async function fetchModelInfo() {
  const response = await fetch(`${getApiBaseUrl()}/model-info`);
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function predictSingleReview(review) {
  const response = await fetch(`${getApiBaseUrl()}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ review }),
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function predictBatchReviews(reviews) {
  const response = await fetch(`${getApiBaseUrl()}/predict-batch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reviews }),
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.json();
}

export async function predictBatchCsv(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${getApiBaseUrl()}/predict-batch/csv`, {
    method: "POST",
    body: formData,
  });
  if (!response.ok) {
    throw new Error(await parseErrorDetail(response));
  }
  return response.text();
}
