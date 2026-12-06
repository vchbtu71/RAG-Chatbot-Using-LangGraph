import MetricDetails from "./MetricDetails.jsx";

function labelStatus(metric) {
  if (metric.status === "pending") return "Pending";
  if (metric.status === "running") return "Running";
  if (metric.status === "unavailable") return "Unavailable";
  if (metric.status === "failed") return "Failed";
  return metric.status === "completed" ? "Completed" : "Unavailable";
}

export default function MetricCard({ metric }) {
  const hasScore = typeof metric.score === "number" && Number.isFinite(metric.score);
  const percent = hasScore ? Math.max(0, Math.min(100, metric.score * 100)) : 0;
  return (
    <article className={`evaluation-metric-card metric-${metric.status}`}>
      <div className="evaluation-metric-heading">
        <strong>{metric.metric_name}</strong>
        <span className={`evaluation-status status-${metric.status}`}>{labelStatus(metric)}</span>
      </div>
      <div className="evaluation-metric-score-row">
        <span className="evaluation-metric-score">{hasScore ? `${(metric.score * 100).toFixed(0)}%` : "—"}</span>
        <span className="evaluation-metric-scale">{hasScore ? `${metric.score.toFixed(2)} / 1.00` : "No score"}</span>
      </div>
      <div className="evaluation-score-track" aria-hidden="true">
        {hasScore && <span style={{ width: `${percent}%` }} />}
      </div>
      <MetricDetails explanation={metric.explanation} />
    </article>
  );
}
