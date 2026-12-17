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

test("a personal workspace is created once and kept in its originating tab", async t => {
  globalThis.sessionStorage = storage();
  globalThis.localStorage = storage();
  localStorage.setItem("contextiq-session", "legacy-token");
  globalThis.window = {};
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "/api/session");
    assert.equal(options.method, "POST");
    return Response.json({ token: "app-session" });
  });
  const { initializeSession } = await import("../src/client.js?personal-workspace");
  await Promise.all([initializeSession(), initializeSession()]);
  assert.equal(fetch.mock.callCount(), 1);
  assert.equal(sessionStorage.getItem("contextiq-bearer"), "app-session");
  assert.equal(localStorage.getItem("contextiq-session"), null);
});

test("an existing tab workspace is reused without creating another session", async () => {
  globalThis.sessionStorage = storage();
  globalThis.localStorage = storage();
  sessionStorage.setItem("contextiq-bearer", "existing-session");
  globalThis.window = {};
  const { initializeSession } = await import("../src/client.js?existing-workspace");
  await initializeSession();
  assert.equal(sessionStorage.getItem("contextiq-bearer"), "existing-session");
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
