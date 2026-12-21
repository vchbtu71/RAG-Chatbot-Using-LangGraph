import { api, request as authenticatedRequest } from "../client.js";

function request(path, options) {
  return api("/evaluation" + path, options);
}

export function startEvaluation(answerId, conversationId, referenceAnswer = null) {
  return request("/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      answer_id: answerId,
      conversation_id: conversationId,
      reference_answer: referenceAnswer || null,
    }),
  });
}

export function getEvaluation(evaluationId, signal) {
  return request(`/${encodeURIComponent(evaluationId)}`, { signal });
}

export function getAnswerHistory(answerId, signal) {
  return request(`/history/${encodeURIComponent(answerId)}`, { signal });
}

export function getAnswerSnapshot(answerId, conversationId, signal) {
  const query = new URLSearchParams({ conversation_id: conversationId });
  return request(`/answer/${encodeURIComponent(answerId)}/snapshot?${query}`, { signal });
}

export function getAnswerAnalytics(conversationId, answerId, signal) {
  const path = `/threads/${encodeURIComponent(conversationId)}/answers/${encodeURIComponent(answerId)}/analytics`;
  return authenticatedRequest(path, { signal }).then((response) => response.json());
}

export function getLatestBenchmark(signal) {
  return authenticatedRequest("/evaluation/benchmarks/latest", { signal }).then((response) => response.json());
}

export function downloadBenchmarkCsv() {
  return authenticatedRequest("/evaluation/benchmarks/export.csv").then((response) => response.blob());
}
