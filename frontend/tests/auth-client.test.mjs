import assert from "node:assert/strict";
import { test } from "node:test";

function storage() {
  const entries = new Map();
  return {
    getItem: key => entries.get(key) ?? null,
    setItem: (key, value) => entries.set(key, value),
    removeItem: key => entries.delete(key),
  };
}

test("sign-in exchanges the ticket once and keeps the session in its originating tab", async t => {
  globalThis.sessionStorage = storage();
  globalThis.localStorage = storage();
  sessionStorage.setItem("contextiq-oidc-verifier", "verifier");
  localStorage.setItem("contextiq-session", "legacy-token");
  const location = { hash: "#signin_ticket=ticket", pathname: "/", search: "" };
  const replaceState = t.mock.fn();
  globalThis.window = { location, history: { replaceState } };
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "/api/auth/exchange");
    assert.deepEqual(JSON.parse(options.body), { ticket: "ticket", verifier: "verifier" });
    return Response.json({ token: "app-session" });
  });
  const { initializeSession } = await import("../src/client.js?handoff");
  await Promise.all([initializeSession(), initializeSession()]);
  assert.equal(fetch.mock.callCount(), 1);
  assert.equal(replaceState.mock.calls[0].arguments[2], "/");
  assert.equal(sessionStorage.getItem("contextiq-oidc-verifier"), null);
  assert.equal(sessionStorage.getItem("contextiq-bearer"), "app-session");
  assert.equal(localStorage.getItem("contextiq-session"), null);
});

test("a rejected bearer clears the session and active thread before emitting expiry", async t => {
  globalThis.sessionStorage = storage();
  globalThis.localStorage = storage();
  sessionStorage.setItem("contextiq-bearer", "expired");
  sessionStorage.setItem("nova-thread-id", "private-thread");
  const dispatchEvent = t.mock.fn(event => {
    assert.equal(event.type, "contextiq-session-expired");
    assert.equal(sessionStorage.getItem("contextiq-bearer"), null);
    assert.equal(sessionStorage.getItem("nova-thread-id"), null);
  });
  globalThis.window = { dispatchEvent };
  t.mock.method(globalThis, "fetch", async (_, options) => {
    assert.equal(options.headers.get("Authorization"), "Bearer expired");
    return Response.json({ detail: "Sign in" }, { status: 401 });
  });
  const { request } = await import("../src/client.js?expiry");
  await assert.rejects(() => request("/threads"), { status: 401 });
  assert.equal(dispatchEvent.mock.callCount(), 1);
});
