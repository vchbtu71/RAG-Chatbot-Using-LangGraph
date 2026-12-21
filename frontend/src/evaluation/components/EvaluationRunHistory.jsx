import { CheckCircle2, Clock3, LoaderCircle, XCircle } from "lucide-react";

function RunStatus({ status }) {
  if (status === "completed") return <CheckCircle2 size={14} />;
  if (status === "failed") return <XCircle size={14} />;
  if (status === "running") return <LoaderCircle size={14} className="spin" />;
  return <Clock3 size={14} />;
}

export default function EvaluationRunHistory({ runs, selectedId, onSelect }) {
  return (
    <section className="evaluation-section evaluation-collapsible-section">
      <details className="evaluation-collapsible">
      <summary><span>Evaluation history</span><span>{runs.length} {runs.length === 1 ? "run" : "runs"}</span></summary>
      <p className="evaluation-muted evaluation-selected-run">Selected run: {selectedId ? selectedId.slice(0, 8) : "none"}</p>
      {runs.length === 0 ? <p className="evaluation-muted">No runs yet.</p> : (
        <div className="evaluation-run-list">
          {runs.map((run) => (
            <button
              type="button"
              key={run.evaluation_id}
              className={`evaluation-run-item ${selectedId === run.evaluation_id ? "selected" : ""}`}
              onClick={() => onSelect(run.evaluation_id)}
            >
              <span className={`evaluation-run-icon status-${run.status}`}><RunStatus status={run.status} /></span>
              <span className="evaluation-run-copy">
                <strong>{run.evaluation_id.slice(0, 8)}</strong>
                <small>{new Date(run.updated_at || run.created_at).toLocaleString()}</small>
              </span>
              <span className="evaluation-run-score">
                {typeof run.overall_score === "number" ? `${(run.overall_score * 100).toFixed(0)}%` : run.status}
              </span>
            </button>
          ))}
        </div>
      )}
      </details>
    </section>
  );
}
