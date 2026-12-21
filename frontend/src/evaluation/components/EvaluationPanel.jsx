import { useCallback, useEffect, useRef, useState } from "react";
import { Activity, ArrowDownToLine, ArrowUpFromLine, Clock3, DollarSign, ShieldCheck, Sigma, X } from "lucide-react";
import { getAnswerAnalytics, getAnswerHistory, getAnswerSnapshot, getEvaluation, startEvaluation } from "../evaluationApi.js";
import EvaluationRunHistory from "./EvaluationRunHistory.jsx";
import MetricCard from "./MetricCard.jsx";
import RetrievedContextList from "./RetrievedContextList.jsx";
import { Analytics } from "../../WorkspaceTools.jsx";
import BenchmarkDashboard from "./BenchmarkDashboard.jsx";

const METRIC_NAMES = ["Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall", "Answer Correctness"];
const TERMINAL = new Set(["completed", "failed"]);

function statusLabel(status) {
  return status ? status[0].toUpperCase() + status.slice(1) : "Not started";
}

const tokenFormat = new Intl.NumberFormat("en-US");
const groundingLabels = {
  verified: "Verified",
  insufficient_evidence: "Insufficient Evidence",
  failed: "Failed",
  not_applicable: "Not Applicable",
  not_available: "Not Available",
};

export function ResponseAnalytics({ data, error, answerId }) {
  const unavailable = "Not available";
  const partial = data?.token_usage_status === "partial";
  const seconds = data?.response_time_seconds;
  const cost = Number(data?.estimated_cost_usd);
  const costText = Number.isFinite(cost) && data?.estimated_cost_usd != null
    ? `$${cost === 0 ? "0.00" : Number(cost.toFixed(12)) === 0 ? cost.toExponential(3) : cost.toFixed(12).replace(/0+$/, "").replace(/\.$/, "")}`
    : unavailable;
  const tokenText = (value) => Number.isInteger(value)
    ? `${tokenFormat.format(value)}${partial ? " · partial" : ""}` : unavailable;
  const grounding = groundingLabels[data?.grounding_status] || "Not Available";
  const cards = [
    { label: "Response Time (seconds)", value: Number.isFinite(seconds) ? seconds.toFixed(2) : unavailable, Icon: Clock3 },
    { label: "Input Tokens", value: tokenText(data?.input_tokens), Icon: ArrowDownToLine },
    { label: "Output Tokens", value: tokenText(data?.output_tokens), Icon: ArrowUpFromLine },
    { label: "Total Tokens", value: tokenText(data?.total_tokens), Icon: Sigma },
    { label: "Estimated API Cost (USD)", value: costText, Icon: DollarSign },
    { label: "Grounding Status", value: grounding, Icon: ShieldCheck, grounding: data?.grounding_status || "not_available" },
  ];
  return <section className="evaluation-section response-analytics" aria-label="Response analytics">
    <div className="evaluation-section-heading"><div><h3>Response analytics</h3><small>Selected answer · {(answerId || data?.answer_id)?.slice(0, 8) || "metrics unavailable"}</small></div></div>
    {error && <p className="response-analytics-note" role="status">Analytics could not be loaded. Saved values are unavailable.</p>}
    {partial && <p className="response-analytics-note" role="status">Token usage is partial because one or more provider calls did not report complete usage.</p>}
    <div className="response-analytics-grid">
      {cards.map(({ label, value, Icon, grounding: state }) => <article className="response-analytics-card" key={label}>
        <div className="response-analytics-card-heading"><Icon size={14} aria-hidden="true"/><span>{label}</span></div>
        <strong className={state ? `response-grounding grounding-${state}` : ""}>{value}</strong>
      </article>)}
    </div>
  </section>;
}

export default function EvaluationPanel({ answer, conversationId, onClose }) {
  const [runs, setRuns] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [snapshot, setSnapshot] = useState(null);
  const [responseAnalytics, setResponseAnalytics] = useState(null);
  const [responseAnalyticsError, setResponseAnalyticsError] = useState("");
  const [loading, setLoading] = useState(true);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const [referenceDraft, setReferenceDraft] = useState("");
  const [view, setView] = useState("response");
  const activeRun = runs.find((run) => run.evaluation_id === selectedId) || null;
  const didStart = useRef("");
  const startLock = useRef(false);
  const runsRef = useRef(runs);
  runsRef.current = runs;

  const refreshHistory = useCallback(async (signal) => {
    const history = (await getAnswerHistory(answer.answer_id, signal))
      .sort((left, right) => new Date(right.created_at) - new Date(left.created_at));
    setRuns(history);
    return history;
  }, [answer.answer_id]);

  const createRun = useCallback(async (referenceAnswer = null) => {
    if (startLock.current) return null;
    startLock.current = true;
    setStarting(true);
    setError("");
    try {
      const started = await startEvaluation(answer.answer_id, conversationId, referenceAnswer);
      setRuns((current) => [started, ...current.filter((item) => item.evaluation_id !== started.evaluation_id)]);
      setSelectedId(started.evaluation_id);
      return started;
    } catch (reason) {
      setError(reason.message);
      return null;
    } finally {
      startLock.current = false;
      setStarting(false);
    }
  }, [answer.answer_id, conversationId]);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError("");
    setRuns([]);
    setSelectedId(null);
    setSnapshot(null);
    setResponseAnalytics(null);
    setResponseAnalyticsError("");
    getAnswerAnalytics(conversationId, answer.answer_id, controller.signal)
      .then((analytics) => {
        if (!controller.signal.aborted) setResponseAnalytics(analytics);
      })
      .catch((reason) => {
        if (!controller.signal.aborted && reason.name !== "AbortError") setResponseAnalyticsError(reason.message);
      });
    Promise.all([
      refreshHistory(controller.signal),
      getAnswerSnapshot(answer.answer_id, conversationId, controller.signal),
    ]).then(([history, answerSnapshot]) => {
      setSnapshot(answerSnapshot);
      if (history.length > 0) setSelectedId(history[0].evaluation_id);
    }).catch((reason) => {
      if (reason.name !== "AbortError") setError(reason.message);
    }).finally(() => setLoading(false));
    return () => controller.abort();
  }, [answer.answer_id, conversationId, refreshHistory]);

  useEffect(() => {
    if (loading || error || didStart.current === `${conversationId}:${answer.answer_id}`) return;
    didStart.current = `${conversationId}:${answer.answer_id}`;
    createRun();
  }, [answer.answer_id, conversationId, loading, error, createRun]);

  useEffect(() => {
    if (!selectedId) return undefined;
    const controller = new AbortController();
    let timeoutId;
    let stopped = false;
    async function poll() {
      try {
        const latest = await getEvaluation(selectedId, controller.signal);
        if (stopped) return;
        setError("");
        setRuns((current) => current.map((run) => run.evaluation_id === selectedId ? latest : run));
        if (latest.status === "failed" && selectedId === latest.evaluation_id) {
          const previousSuccess = runsRef.current.find((run) => run.evaluation_id !== latest.evaluation_id && run.status === "completed");
          if (previousSuccess) setSelectedId(previousSuccess.evaluation_id);
        }
        if (!TERMINAL.has(latest.status)) timeoutId = window.setTimeout(poll, 1800);
      } catch (reason) {
        if (!stopped && reason.name !== "AbortError") {
          setError(reason.message);
          timeoutId = window.setTimeout(poll, 3000);
        }
      }
    }
    poll();
    return () => {
      stopped = true;
      controller.abort();
      window.clearTimeout(timeoutId);
    };
  }, [selectedId]);

  async function rerun() {
    const created = await createRun(referenceDraft.trim() || null);
    if (created) setReferenceDraft("");
  }

  const metrics = activeRun?.metrics || [];
  const metricByName = new Map(metrics.map((metric) => [metric.metric_name.toLowerCase(), metric]));
  const availableCount = metrics.filter((metric) => metric.status === "completed" && typeof metric.score === "number").length;
  const referenceAvailable = activeRun?.reference_available === true;
  const evaluationInProgress = runs.some((run) => run.status === "pending" || run.status === "running");
  const newestRun = runs[0] || null;
  const newestFailedRun = newestRun?.status === "failed" ? newestRun : null;

  return (
    <aside className="evaluation-panel" aria-label="Answer evaluation" aria-busy={loading || starting}>
      <header className="evaluation-panel-header">
        <div className="evaluation-panel-title"><span><Activity size={17} /></span><div><strong>Answer evaluation</strong><small>Answer {answer.answer_id.slice(0, 8)}</small></div></div>
        <button type="button" className="evaluation-close" onClick={onClose} aria-label="Close evaluation panel"><X size={18} /></button>
      </header>
      <nav className="evaluation-tabs" aria-label="Evaluation views">
        <button type="button" className={view === "response" ? "active" : ""} onClick={() => setView("response")}>Response</button>
        <button type="button" className={view === "answer" ? "active" : ""} onClick={() => setView("answer")}>Answer metrics</button>
        <button type="button" className={view === "workspace" ? "active" : ""} onClick={() => setView("workspace")}>Workspace analytics</button>
        <button type="button" className={view === "benchmark" ? "active" : ""} onClick={() => setView("benchmark")}>Benchmark</button>
      </nav>
      <div className="evaluation-panel-scroll">
        {view === "answer" && error && <div className="evaluation-error" role="alert">{error}</div>}
        {view === "response" ? (loading ? <div className="evaluation-loading"><span className="spin"><Activity size={18} /></span>Loading response analytics...</div> : <ResponseAnalytics data={responseAnalytics} error={responseAnalyticsError} answerId={answer.answer_id} />) : view === "benchmark" ? <BenchmarkDashboard /> : view === "workspace" ? <Analytics /> : loading ? <div className="evaluation-loading"><span className="spin"><Activity size={18} /></span>Loading saved evaluation data…</div> : (
          <>
            <section className="evaluation-summary">
              <div><span className={`evaluation-status status-${activeRun?.status || "pending"}`}>{statusLabel(activeRun?.status)}</span><small>{activeRun ? new Date(activeRun.updated_at || activeRun.created_at).toLocaleString() : "No evaluation run selected"}</small></div>
              <strong>{typeof activeRun?.overall_score === "number" ? `${(activeRun.overall_score * 100).toFixed(0)}%` : "—"}</strong>
              <p>{availableCount} of {METRIC_NAMES.length} metrics scored</p>
            </section>
            {newestFailedRun && activeRun?.evaluation_id !== newestFailedRun.evaluation_id && <div className="evaluation-run-fallback" role="status">
              The latest run failed. Showing the previous successful run <strong>{activeRun?.evaluation_id.slice(0, 8)}</strong>.
              <button type="button" onClick={() => setSelectedId(newestFailedRun.evaluation_id)}>View failed run {newestFailedRun.evaluation_id.slice(0, 8)}</button>
            </div>}

            <button type="button" className="evaluation-rerun evaluation-rerun-primary" onClick={rerun} disabled={starting || evaluationInProgress}>
              {starting ? "Starting evaluation…" : evaluationInProgress ? "Evaluation in progress…" : "Run Evaluation Again"}
            </button>

            <section className="evaluation-section evaluation-collapsible-section">
              <details className="evaluation-collapsible">
                <summary><span>Reference answer</span><span>{referenceAvailable ? "Supplied" : "Optional"}</span></summary>
                {referenceAvailable && activeRun?.reference_answer ? <blockquote className="evaluation-reference">{activeRun.reference_answer}</blockquote> : <p className="evaluation-muted">No reference answer was supplied. Context recall and answer correctness require one. Context precision uses the RAGAS reference-free variant.</p>}
                <label className="evaluation-reference-label" htmlFor="evaluation-reference-input">Reference answer for the next run <span>Optional</span></label>
                <textarea id="evaluation-reference-input" value={referenceDraft} onChange={(event) => setReferenceDraft(event.target.value)} placeholder="Paste a trusted reference answer…" rows={3} />
              </details>
            </section>

            <section className="evaluation-section">
              <div className="evaluation-section-heading"><h3>RAGAS metrics</h3><span>5 measures</span></div>
              <div className="evaluation-metric-grid">
                {METRIC_NAMES.map((name) => {
                  const metric = metricByName.get(name.toLowerCase());
                  const missingStatus = activeRun?.status === "pending" || activeRun?.status === "running"
                    ? activeRun.status
                    : activeRun?.status === "failed" ? "failed" : "unavailable";
                  const missingExplanation = missingStatus === "pending" || missingStatus === "running"
                    ? "This metric is waiting for the evaluation run to return a result."
                    : missingStatus === "failed" ? "The evaluation failed before this metric returned a result."
                      : "This result did not include this metric.";
                  return metric ? <MetricCard key={name} metric={metric} /> : (
                    <MetricCard key={name} metric={{ metric_name: name, score: null, status: missingStatus, explanation: missingExplanation }} />
                  );
                })}
              </div>
            </section>

            <EvaluationRunHistory runs={runs} selectedId={selectedId} onSelect={setSelectedId} />
            <RetrievedContextList contexts={snapshot?.contexts || []}
              retrievalStatus={snapshot?.retrieval_status || answer.retrieval_status}
              retrievalCounts={snapshot?.retrieval_counts || answer.retrieval_counts || {}}
              retrievedChunkCount={snapshot?.retrieved_chunk_count ?? answer.retrieved_chunk_count} />
          </>
        )}
      </div>
    </aside>
  );
}
