export const API_URL = (import.meta.env?.VITE_API_URL || "").replace(/\/$/, "");
const sessionKey = "contextiq-bearer";
const verifierKey = "contextiq-oidc-verifier";
let completingLogin;

export function saveSession(value) {
  sessionStorage.setItem(sessionKey, value.token);
  sessionStorage.removeItem("nova-thread-id");
}

function clearSession() {
  sessionStorage.removeItem(sessionKey);
  sessionStorage.removeItem("nova-thread-id");
  localStorage.removeItem("contextiq-session");
  localStorage.removeItem("nova-thread-id");
  localStorage.removeItem("nova-thread-id");
}

export async function googleSignIn() {
  const encode = bytes => btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  const verifier = encode(crypto.getRandomValues(new Uint8Array(32)));
  const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier));
  sessionStorage.setItem(verifierKey, verifier);
  window.location.assign(API_URL + "/api/auth/google/start?challenge=" + encode(new Uint8Array(hash)));
}

export function initializeSession() {
  localStorage.removeItem("contextiq-session");
  if (!completingLogin) {
    completingLogin = (async () => {
      const fragment = new URLSearchParams(window.location.hash.slice(1));
      const ticket = fragment.get("signin_ticket");
      if (!ticket && !fragment.has("signin_error")) return;
      window.history.replaceState(null, "", window.location.pathname + window.location.search);
      const verifier = sessionStorage.getItem(verifierKey);
      sessionStorage.removeItem(verifierKey);
      if (!ticket || !verifier) throw new Error("Google sign-in could not be verified. Start again.");
      try {
        saveSession(await api("/auth/exchange", jsonBody({ticket, verifier})));
      } catch (error) {
        throw new Error(error.message);
      }
    })();
  }
  return completingLogin;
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
    if (response.status === 401 && token && sessionStorage.getItem(sessionKey) === token
        && !["/login","/auth/exchange"].includes(path)) {
      clearSession();
      window.dispatchEvent(new Event("contextiq-session-expired"));
    }
    const error = new Error(typeof data.detail === "string" ? data.detail : "Request failed (" + response.status + ")");
    error.status = response.status;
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

export async function streamAnswer(path, data, onEvent) {
  const options = jsonBody(data);
  options.headers.Accept = "application/x-ndjson";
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
