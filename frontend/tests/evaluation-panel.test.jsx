import React from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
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

  it("keeps response analytics in its own tab, separate from RAGAS metrics", async () => {
    analytics.mockResolvedValue({ answer_id: "answer-tabs", response_time_seconds: 1.5 });
    render(<EvaluationPanel answer={{ answer_id: "answer-tabs", content: "Answer." }} conversationId="thread-a" onClose={vi.fn()} />);
    expect(await screen.findByLabelText("Response analytics")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Answer metrics" }));
    await waitFor(() => expect(screen.getByText("RAGAS metrics")).toBeInTheDocument());
    expect(screen.queryByLabelText("Response analytics")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Response" }));
    expect(await screen.findByLabelText("Response analytics")).toBeInTheDocument();
    expect(screen.queryByText("RAGAS metrics")).not.toBeInTheDocument();
  });

  it("keeps reference, history and retrieved contexts collapsed and supports run selection", async () => {
    history.mockResolvedValue([
      { evaluation_id: "success1", answer_id: "answer-ui", status: "completed", metrics: [], created_at: "2026-01-02T00:00:00Z" },
      { evaluation_id: "failed001", answer_id: "answer-ui", status: "failed", metrics: [], created_at: "2026-01-01T00:00:00Z" },
    ]);
    snapshot.mockResolvedValue({
      contexts: [{ content: "Stored evidence from page 4.", metadata: { source: "guide.pdf", page: 4 } }],
      retrieved_chunk_count: 1, retrieval_status: "retrieved", retrieval_counts: { dense: 3, sparse: 2, rrf: 2 },
    });
    start.mockResolvedValue({ answer_id: "answer-ui", conversation_id: "thread-a", evaluation_id: "pending01", status: "pending", created_at: new Date().toISOString() });
    render(<EvaluationPanel answer={{ answer_id: "answer-ui", content: "Answer." }} conversationId="thread-a" onClose={vi.fn()} />);
    fireEvent.click(await screen.findByRole("button", { name: "Answer metrics" }));

    await waitFor(() => expect(document.querySelectorAll(".evaluation-collapsible")).toHaveLength(3));
    expect([...document.querySelectorAll(".evaluation-collapsible")].every((item) => !item.open)).toBe(true);
    expect(document.querySelectorAll(".evaluation-collapsible")[1].querySelector("summary")).toHaveTextContent("3 runs");

    fireEvent.click(screen.getByText("Evaluation history"));
    fireEvent.click(await screen.findByRole("button", { name: /success1/ }));
    await waitFor(() => expect(screen.getByText("Selected run: success1")).toBeInTheDocument());
    expect(screen.getByRole("button", { name: /success1/ })).toHaveClass("selected");

    fireEvent.click(screen.getByText("Retrieved contexts"));
    expect(await screen.findByText("Stored evidence from page 4.")).toBeInTheDocument();
    expect(screen.getByLabelText("Retrieval stage counts")).toHaveTextContent(/Dense 3.*Sparse 2.*RRF 2/);
  });

  it("prevents overlapping manual evaluations and keeps the previous successful run visible after failure", async () => {
    history.mockResolvedValue([
      { evaluation_id: "success1", answer_id: "answer-ui", status: "completed", metrics: [], created_at: "2026-01-01T00:00:00Z" },
    ]);
    start.mockResolvedValue({ answer_id: "answer-ui", conversation_id: "thread-a", evaluation_id: "failed01", status: "pending", created_at: new Date().toISOString() });
    evaluation.mockImplementation(async (id) => id === "failed01"
      ? { evaluation_id: id, answer_id: "answer-ui", status: "failed", metrics: [], updated_at: new Date().toISOString() }
      : { evaluation_id: id, answer_id: "answer-ui", status: "completed", metrics: [], updated_at: new Date().toISOString() });
    render(<EvaluationPanel answer={{ answer_id: "answer-ui", content: "Answer." }} conversationId="thread-a" onClose={vi.fn()} />);
    fireEvent.click(await screen.findByRole("button", { name: "Answer metrics" }));
    expect(await screen.findByRole("status")).toHaveTextContent("The latest run failed. Showing the previous successful run success1.");
    const rerunButton = screen.getByRole("button", { name: "Run Evaluation Again" });
    expect(rerunButton).toBeVisible();
    expect(rerunButton).toBeEnabled();

    fireEvent.click(screen.getByRole("button", { name: /View failed run failed01/ }));
    await waitFor(() => expect(screen.getByText("Selected run: failed01")).toBeInTheDocument());

    fireEvent.click(screen.getByText("Reference answer"));
    fireEvent.change(screen.getByLabelText(/Reference answer for the next run/), { target: { value: "Trusted reference text." } });
    start.mockResolvedValueOnce({ answer_id: "answer-ui", conversation_id: "thread-a", evaluation_id: "next-run1", status: "pending", created_at: new Date().toISOString() });
    fireEvent.click(rerunButton);
    await waitFor(() => expect(start).toHaveBeenCalledWith("answer-ui", "thread-a", "Trusted reference text."));
    expect(screen.getByRole("button", { name: /Evaluation in progress/ })).toBeDisabled();
  });

  it("prevents repeated evaluation clicks from submitting duplicate requests", async () => {
    render(<EvaluationPanel answer={{ answer_id: "answer-click", content: "Answer." }} conversationId="thread-a" onClose={vi.fn()} />);
    await waitFor(() => expect(start).toHaveBeenCalledTimes(1));
    fireEvent.click(await screen.findByRole("button", { name: "Answer metrics" }));
    fireEvent.click(screen.getByText("Reference answer"));
    let release;
    start.mockClear();
    start.mockImplementation(() => new Promise((resolve) => { release = resolve; }));
    const runButton = screen.getByRole("button", { name: "Run Evaluation Again" });
    fireEvent.click(runButton);
    fireEvent.click(runButton);
    expect(start).toHaveBeenCalledTimes(1);
    release({ answer_id: "answer-click", conversation_id: "thread-a", evaluation_id: "pending02", status: "pending", created_at: new Date().toISOString() });
  });
});
