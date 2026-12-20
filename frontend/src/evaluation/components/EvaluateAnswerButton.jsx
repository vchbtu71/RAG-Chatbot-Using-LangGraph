import { AlertCircle, ChartNoAxesColumn, LoaderCircle } from "lucide-react";

export default function EvaluateAnswerButton({ answerId, onClick, loading = false }) {
  const available = typeof answerId === "string" && answerId.trim().length > 0;
  return (
    <div className="evaluate-answer-wrap">
      <button
        type="button"
        className="evaluate-answer-button"
        disabled={!available || loading}
        aria-busy={loading}
        title={available ? "Evaluate this response" : "This response has no evaluation ID."}
        onClick={onClick}
      >
        {loading ? <LoaderCircle className="evaluate-answer-spinner" size={15} aria-hidden="true" /> : available ? <ChartNoAxesColumn size={15} aria-hidden="true" /> : <AlertCircle size={15} aria-hidden="true" />}
        Evaluate response
      </button>
      {!available && <span className="evaluate-answer-hint">Evaluation is unavailable because this answer has no ID.</span>}
    </div>
  );
}
