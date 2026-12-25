import { API_BASE, LANGUAGES } from "./constants";

async function parseResponse(res) {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    // FastAPI puts a structured refusal in `detail` as an object, so read its message
    // rather than letting String(object) reach a farmer as "[object Object]".
    const detail = data?.detail;
    const text =
      data?.error?.message ||
      (typeof detail === "string" ? detail : detail?.message) ||
      "Request failed.";
    const err = new Error(text);
    err.status = res.status;   // the caller needs 503 to tell "no model loaded" from a real failure
    if (detail && typeof detail === "object") err.detail = detail;  // e.g. the capture-gate reason
    throw err;
  }
  return data;
}

let activeAudio = null;
let speechRun = 0; // changes on every stop, so stopped speech cannot start late or report "done"

export function stopRegionalSpeech() {
  speechRun += 1;
  if (activeAudio) {
    activeAudio.pause();
    activeAudio = null;
  }
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
}

export async function playRegionalSpeech(text, language, onDone) {
  stopRegionalSpeech();
  const run = speechRun;
  const done = () => { if (run === speechRun && onDone) onDone(); };
  try {
    const res = await fetch(`${API_BASE}/api/voice/tts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, language }),
    });
    if (res.ok) {
      const blob = await res.blob();
      if (run !== speechRun) return;
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      activeAudio = audio;
      audio.onended = () => {
        URL.revokeObjectURL(url);
        activeAudio = null;
        done();
      };
      audio.onerror = () => {
        URL.revokeObjectURL(url);
        activeAudio = null;
        done();
      };
      await audio.play();
      return;
    }
  } catch {
    // Fallback to browser SpeechSynthesis below
  }

  if (run !== speechRun) return;
  if ("speechSynthesis" in window) {
    const u = new SpeechSynthesisUtterance(text);
    const l = LANGUAGES.find((item) => item.code === language);
    u.lang = l ? l.speechLang : "en-IN";
    u.onend = done;
    u.onerror = done;
    window.speechSynthesis.speak(u);
  } else {
    done();
  }
}

export async function transcribeVoiceBlob(blob, language) {
  const fd = new FormData();
  fd.append("audio", blob, "voice.webm");
  fd.append("language", language);
  const res = await fetch(`${API_BASE}/api/voice/stt`, {
    method: "POST",
    body: fd,
  });
  return parseResponse(res);
}

// Send coordinates only when the farmer has set them, so we never show another place's weather.
// The signed-in farmer. Scans and farm records belong to one login.
export function authHeaders() {
  const token = localStorage.getItem("nexora_token");
  return token ? { Authorization: `Bearer ${token}` } : {};
}

function coordParams(lat, lon) {
  if (lat === null || lat === undefined || lon === null || lon === undefined) return {};
  return { lat: String(lat), lon: String(lon) };
}

export async function fetchInitialDashboard({ location, lat, lon, crop, growthStage }) {
  const q = new URLSearchParams({
    location: location || "",
    ...coordParams(lat, lon),
    crop,
    growth_stage: growthStage,
  });

  const [weatherRes, outbreaksRes, modelsRes, historyRes, regionalRes] = await Promise.all([
    fetch(`${API_BASE}/api/weather/alerts?${q.toString()}`),
    fetch(`${API_BASE}/api/weather/outbreaks`),
    fetch(`${API_BASE}/api/models/status`),
    fetch(`${API_BASE}/api/history`, { headers: authHeaders() }),
    fetch(`${API_BASE}/api/diseases/resources/regional?location=${encodeURIComponent(location)}`),
  ]);

  const [weather, outbreaks, modelsData, history, regionalResource] = await Promise.all([
    weatherRes.ok ? weatherRes.json() : null,
    outbreaksRes.ok ? outbreaksRes.json() : [],
    modelsRes.ok ? modelsRes.json() : { models: [] },
    historyRes.ok ? historyRes.json() : [],
    regionalRes.ok ? regionalRes.json() : null,
  ]);

  return {
    weather,
    outbreaks,
    models: modelsData.models || [],
    history,
    regionalResource,
  };
}

export async function fetchRegionalResource(location) {
  const res = await fetch(
    `${API_BASE}/api/diseases/resources/regional?location=${encodeURIComponent(location)}`
  );
  return parseResponse(res);
}

export async function fetchWeatherAlert({ location, lat, lon, crop, growthStage }) {
  const q = new URLSearchParams({
    location: location || "",
    ...coordParams(lat, lon),
    crop,
    growth_stage: growthStage,
  });
  const res = await fetch(`${API_BASE}/api/weather/alerts?${q.toString()}`);
  return parseResponse(res);
}

export async function fetchForecastingReport({ location, lat, lon, crop, growthStage }) {
  const params = {
    location: location || "",
    ...coordParams(lat, lon),
    crop: crop || "Paddy (Rice)",
    growth_stage: growthStage || "Vegetative / Tillering",
  };
  const q = new URLSearchParams(params);
  const res = await fetch(`${API_BASE}/api/weather/forecasting?${q.toString()}`);
  return parseResponse(res);
}

export async function fetchFieldHealth(area, token) {
  const res = await fetch(`${API_BASE}/api/geo/field-health`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
    body: JSON.stringify(area),
  });
  return parseResponse(res);
}

// Every matching place in India, so the farmer can pick the right one when names repeat.
export async function searchPlaces(name, state) {
  const q = new URLSearchParams({ name, count: "100", language: "en", format: "json", countryCode: "IN" });
  const res = await fetch(`https://geocoding-api.open-meteo.com/v1/search?${q}`);
  if (!res.ok) throw new Error("Place search is not available right now.");
  const plain = (t) => (t || "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  return ((await res.json()).results || [])
    .filter((p) => p.feature_code?.startsWith("PPL") && (!state || plain(p.admin1) === plain(state)))
    .slice(0, 8);
}

export async function runDiagnoseStep(payload) {
  const res = await fetch(`${API_BASE}/api/predict/diagnose-step`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(payload),
  });
  return parseResponse(res);
}

export async function fetchDiseaseReports(limit = 10) {
  const res = await fetch(`${API_BASE}/api/predict/reports?limit=${limit}`, { headers: authHeaders() });
  return parseResponse(res);
}

export async function reportOutbreakSignal(payload) {
  const res = await fetch(`${API_BASE}/api/weather/outbreaks`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseResponse(res);
}

export async function saveMyProfile(payload, token) {
  const res = await fetch(`${API_BASE}/api/auth/update-profile`, {
    method: "PUT",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
    body: JSON.stringify(payload),
  });
  return parseResponse(res);
}

export async function registerFarmer(payload) {
  const res = await fetch(`${API_BASE}/api/farmers/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(payload),
  });
  return parseResponse(res);
}

export async function predictLeafScan({
  imageFiles,
  language,
  cropMode,
  cropName,
  growthStage,
  humidityPercent,
}) {
  const formData = new FormData();
  const files = Array.isArray(imageFiles) ? imageFiles : [imageFiles];
  files.slice(0, 3).forEach((file) => formData.append("images", file));
  formData.append("language", language);
  formData.append("crop_mode", cropMode);
  formData.append("crop_name", cropName);
  formData.append("growth_stage", growthStage);
  if (humidityPercent !== null && humidityPercent !== undefined) {
    formData.append("humidity_percent", String(humidityPercent));
  }

  const res = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    headers: authHeaders(),
    body: formData,
  });
  return parseResponse(res);
}

export async function refineRootCause(payload) {
  const res = await fetch(`${API_BASE}/api/investigate/refine`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseResponse(res);
}

export async function sendAssistantMessage(payload, token) {
  const res = await fetch(`${API_BASE}/api/assistant/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(token ? { Authorization: `Bearer ${token}` } : {}) },
    body: JSON.stringify(payload),
  });
  return parseResponse(res);
}

// body is a FormData recording, or a plain object sent as JSON.
export async function callApi(path, token, body) {
  const isForm = body instanceof FormData;
  const res = await fetch(`${API_BASE}/api/call/${path}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}`, ...(isForm ? {} : { "Content-Type": "application/json" }) },
    body: isForm ? body : JSON.stringify(body),
  });
  return parseResponse(res);
}

export async function verifyScanEntry(scanId, payload) {
  const res = await fetch(`${API_BASE}/api/history/${scanId}/verify`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(payload),
  });
  return parseResponse(res);
}

export async function clearScanHistory() {
  const res = await fetch(`${API_BASE}/api/history`, { method: "DELETE", headers: authHeaders() });
  return parseResponse(res);
}

export async function fetchCases() {
  return parseResponse(await fetch(`${API_BASE}/api/cases`, { headers: authHeaders() }));
}

export async function fetchCase(number) {
  return parseResponse(await fetch(`${API_BASE}/api/cases/${number}`, { headers: authHeaders() }));
}

export async function answerCase(number, payload) {
  const res = await fetch(`${API_BASE}/api/cases/${number}/answer`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(payload),
  });
  return parseResponse(res);
}
