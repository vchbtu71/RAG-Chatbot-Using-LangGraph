export const API_URL = (import.meta.env?.VITE_API_URL || "").replace(/\/$/, "");
const sessionKey = "contextiq-bearer";
let initializingSession;

export function saveSession(value) {
  sessionStorage.setItem(sessionKey, value.token);
  sessionStorage.removeItem("nova-thread-id");
}

function clearSession() {
  sessionStorage.removeItem(sessionKey);
  sessionStorage.removeItem("nova-thread-id");
  localStorage.removeItem("contextiq-session");
  localStorage.removeItem("nova-thread-id");
}

export function initializeSession() {
  localStorage.removeItem("contextiq-session");
  if (sessionStorage.getItem(sessionKey)) return Promise.resolve();
  if (!initializingSession) {
    initializingSession = api("/session", { method: "POST" })
      .then(saveSession)
      .catch(error => { initializingSession = null; throw error; });
  }
  return initializingSession;
}

export async function logout() {
  await request("/logout", {method:"POST"});
  clearSession();
  window.location.reload();
}

export async function request(path, options = {}) {
  const headers = new Headers(options.headers);
  const token = sessionStorage.getItem(sessionKey);
  if (token) headers.set("Authorization", "Bearer " + token);
  const response = await fetch(API_URL + "/api" + path, { ...options, headers, credentials:"omit" });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    if (response.status === 401 && token && sessionStorage.getItem(sessionKey) === token) {
      clearSession();
      window.dispatchEvent(new Event("contextiq-session-expired"));
    }
    const detail = data.detail;
    const message = typeof detail === "string" ? detail
      : typeof detail?.message === "string" ? detail.message
        : "Request failed (" + response.status + ")";
    const error = new Error(message);
    error.status = response.status;
    if (detail && typeof detail === "object") error.detail = detail;
    throw error;
  }
  return response;
}

export async function api(path, options) {
  return (await request(path, options)).json();
}

export function jsonBody(data, method = "POST") {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) };
}

export async function streamAnswer(path, data, onEvent, signal) {
  const options = jsonBody(data);
  options.headers.Accept = "application/x-ndjson";
  options.signal = signal;
  const reader = (await request(path, options)).body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "", answer;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.type === "error") throw new Error(event.value);
        if (event.type === "answer") answer = event.value;
        else onEvent(event);
      }
    }
  } finally {
    reader.releaseLock();
  }
  if (!answer) throw new Error("Connection closed before the answer finished.");
  return answer;
}
