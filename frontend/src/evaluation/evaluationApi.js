const API_URL = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

async function request(path, options) {
  let response;
  try {
    response = await fetch(`${API_URL}/api/evaluation${path}`, options);
  } catch {
    throw new Error("Could not reach the evaluation API. Check the backend URL and connection.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `Evaluation request failed (${response.status}).`);
  }
  return response.json();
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
