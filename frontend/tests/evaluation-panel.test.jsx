import React from "react";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import EvaluationPanel, { ResponseAnalytics } from "../src/evaluation/components/EvaluationPanel.jsx";

const { history, snapshot, analytics, evaluation, start } = vi.hoisted(() => ({
  history: vi.fn(), snapshot: vi.fn(), analytics: vi.fn(), evaluation: vi.fn(), start: vi.fn(),
}));

vi.mock("../src/evaluation/evaluationApi.js", () => ({
  getAnswerHistory: history,
  getAnswerSnapshot: snapshot,
  getAnswerAnalytics: analytics,
  getEvaluation: evaluation,
  startEvaluation: start,
}));

describe("answer-specific response analytics", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    history.mockResolvedValue([]);
    snapshot.mockResolvedValue({ contexts: [], retrieved_chunk_count: 0 });
    evaluation.mockImplementation(async (evaluation_id) => ({
      evaluation_id, status: "completed", metrics: [], updated_at: new Date().toISOString(),
    }));
    start.mockImplementation(async (answer_id, conversation_id) => ({
      answer_id, conversation_id, evaluation_id: `eval-${answer_id}`, status: "pending", created_at: new Date().toISOString(),
    }));
  });
  afterEach(cleanup);

  it("renders exactly six cards and reloads analytics by selected answer id", async () => {
    analytics.mockImplementation(async (_conversationId, answerId) => ({
      answer_id: answerId, response_time_seconds: answerId === "answer-a" ? 1.23 : 2.34,
      input_tokens: answerId === "answer-a" ? 100 : 200, output_tokens: 25, total_tokens: answerId === "answer-a" ? 125 : 225,
      token_usage_status: "complete", estimated_cost_usd: 0.00001234,
      grounding_status: answerId === "answer-a" ? "verified" : "not_applicable",
    }));
    const props = { answer: { answer_id: "answer-a", content: "A." }, conversationId: "thread-a", onClose: vi.fn() };
    const rendered = render(<EvaluationPanel {...props} />);
    const section = await screen.findByLabelText("Response analytics");
    await waitFor(() => expect(section.querySelectorAll(".response-analytics-card")).toHaveLength(6));
    expect(section).toHaveTextContent("Selected answer · answer-a");
    expect(section).toHaveTextContent("1.23");
    expect(section).toHaveTextContent("Verified");
    expect(analytics).toHaveBeenCalledWith("thread-a", "answer-a", expect.any(AbortSignal));

    rendered.rerender(<EvaluationPanel {...props} answer={{ answer_id: "answer-b", content: "B." }} />);
    const updatedSection = await screen.findByLabelText("Response analytics");
    await waitFor(() => expect(updatedSection).toHaveTextContent("Selected answer · answer-b"));
    expect(updatedSection).toHaveTextContent("2.34");
    expect(updatedSection).toHaveTextContent("Not Applicable");
    expect(analytics).toHaveBeenCalledWith("thread-a", "answer-b", expect.any(AbortSignal));
  });

  it("marks partial provider usage and leaves unknown values unavailable", () => {
    render(<ResponseAnalytics data={{
      answer_id: "old-answer", input_tokens: 14, output_tokens: null, total_tokens: 14,
      token_usage_status: "partial", response_time_seconds: null, estimated_cost_usd: null,
      grounding_status: "not_available",
    }} />);
    const section = screen.getByLabelText("Response analytics");
    expect(section.querySelectorAll(".response-analytics-card")).toHaveLength(6);
    expect(section).toHaveTextContent("14 · partial");
    expect(section).toHaveTextContent("Not available");
    expect(section).toHaveTextContent("Not Available");
  });
});
