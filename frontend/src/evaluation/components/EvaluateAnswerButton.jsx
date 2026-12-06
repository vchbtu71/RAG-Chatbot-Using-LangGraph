import { Activity, AlertCircle } from "lucide-react";

export default function EvaluateAnswerButton({ answerId, onClick }) {
  const available = typeof answerId === "string" && answerId.trim().length > 0;
  return (
    <div className="evaluate-answer-wrap">
      <button
        type="button"
        className="evaluate-answer-button"
        disabled={!available}
        title={available ? "Evaluate this answer" : "This answer has no evaluation ID."}
        onClick={onClick}
      >
        {available ? <Activity size={14} /> : <AlertCircle size={14} />}
        Evaluate Answer
      </button>
      {!available && <span className="evaluate-answer-hint">Evaluation is unavailable because this answer has no ID.</span>}
    </div>
  );
}
