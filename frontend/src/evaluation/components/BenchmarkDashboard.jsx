import { useEffect, useState } from "react";
import { Download, RefreshCw } from "lucide-react";
import { downloadBenchmarkCsv, getLatestBenchmark } from "../evaluationApi.js";

const LABELS = {
  dense: "A · Dense baseline",
  hybrid_rrf: "B · Hybrid + RRF",
  hybrid_reranked: "C · Hybrid + reranker",
  adaptive_agentic: "D · Adaptive agent",
};
const pct = (value) => typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "—";
const ms = (value) => typeof value === "number" ? `${value.toFixed(1)} ms` : "—";

export default function BenchmarkDashboard() {
  const [report, setReport] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  async function refresh(signal) {
    setLoading(true); setError("");
    try { setReport(await getLatestBenchmark(signal)); }
    catch (reason) { if (reason.name !== "AbortError") setError(reason.status === 404 ? "No benchmark report yet. Run the documented benchmark command first." : reason.message); }
    finally { setLoading(false); }
  }
  useEffect(() => { const controller = new AbortController(); refresh(controller.signal); return () => controller.abort(); }, []);
  async function exportCsv() {
    try {
      const blob = await downloadBenchmarkCsv();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a"); link.href = url; link.download = "rag-benchmark-latest.csv"; link.click();
      URL.revokeObjectURL(url);
    } catch (reason) { setError(reason.message); }
  }
  const summary = report?.summary || {};
  const arms = Object.keys(LABELS).filter((arm) => summary[arm]);
  return <section className="evaluation-section benchmark-dashboard" aria-label="RAG benchmark comparison">
    <div className="evaluation-section-heading"><div><h3>RAG benchmark</h3><span>{report?.dataset_version || "Versioned evaluation"}</span></div>
      <div className="benchmark-actions"><button type="button" onClick={() => refresh()} aria-label="Refresh benchmark"><RefreshCw size={15} /></button>
        <button type="button" onClick={exportCsv} aria-label="Export benchmark CSV"><Download size={15} /> CSV</button></div>
    </div>
    {error && <p className="evaluation-muted" role="status">{error}</p>}
    {loading && !report && <p className="evaluation-muted">Loading latest report…</p>}
    {report && <>
      <p className="benchmark-run-meta">Run {report.run_id?.slice(0, 8)} · {report.created_at ? new Date(report.created_at).toLocaleString() : ""} · {report.queries?.length || 0} cases</p>
      <div className="benchmark-table-wrap"><table className="benchmark-table"><thead><tr><th>Pipeline</th><th>Recall@5</th><th>MRR@5</th><th>Latency</th><th>P95</th></tr></thead>
        <tbody>{arms.map((arm) => { const row = summary[arm]; return <tr key={arm}><th>{LABELS[arm]}</th><td>{pct(row.recall_at_5 ?? row.hit_at_5)}</td><td>{pct(row.mrr_at_5)}</td><td>{ms(row.mean_retrieval_ms ?? row.mean_end_to_end_ms)}</td><td>{ms(row.p95_retrieval_ms ?? row.p95_end_to_end_ms)}</td></tr>; })}</tbody></table></div>
      <div className="benchmark-detail-grid">{["faithfulness", "answer relevancy", "context precision", "context recall", "answer correctness"].map((metric) => {
        const values = arms.map((arm) => [arm, summary[arm].judge_metrics?.[metric] || summary[arm].ragas?.[metric]]).filter(([, value]) => value);
        return <div key={metric}><span>{metric}</span><strong>{values.length ? values.map(([arm, value]) => `${LABELS[arm].slice(0,1)} ${pct(value.mean)}`).join(" · ") : "Not measured"}</strong></div>;
      })}</div>
      {report.limitations?.length > 0 && <details className="benchmark-limitations"><summary>Run scope and limitations</summary><ul>{report.limitations.map((item) => <li key={item}>{item}</li>)}</ul></details>}
      {(report.queries || []).some((row) => row.error) && <details className="benchmark-limitations"><summary>Failed cases</summary><ul>{report.queries.filter((row) => row.error).slice(0, 8).map((row) => <li key={`${row.pipeline}-${row.case_id}`}>{row.case_id} · {row.pipeline}: {row.error}</li>)}</ul></details>}
      {(report.queries || []).some((row) => row.has_relevant_sources && (row.source_recall_at_5 ?? 0) < 1) && <details className="benchmark-limitations"><summary>Retrieval misses</summary><ul>{report.queries.filter((row) => row.has_relevant_sources && (row.source_recall_at_5 ?? 0) < 1).slice(0, 8).map((row) => <li key={`${row.pipeline}-${row.case_id}`}>{row.case_id} · {row.pipeline} · recall {pct(row.source_recall_at_5)} · expected {row.supporting_source_ids?.join(", ") || "labeled source"}</li>)}</ul></details>}
    </>}
  </section>;
}
