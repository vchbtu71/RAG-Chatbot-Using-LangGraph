export default function MetricDetails({ explanation }) {
  return <p className="evaluation-metric-explanation">{explanation || "No explanation was provided."}</p>;
}
