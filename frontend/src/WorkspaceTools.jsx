import { useEffect, useRef, useState } from "react";
import { api, jsonBody, request } from "./client.js";

export function Sources({ sources, threadId, answerId, onError }) {
  const [preview, setPreview] = useState(null);
  const [previewError, setPreviewError] = useState("");
  const [saved, setSaved] = useState("");
  const [report, setReport] = useState(null);
  const [sourceState, setSourceState] = useState({});
  useEffect(() => () => { if (preview?.blob) URL.revokeObjectURL(preview.blob); }, [preview]);
  async function view(meta) {
    setPreviewError("");
    try {
      const path = meta.resume ? "/resume" : "/threads/" + threadId + "/documents/" + meta.document_id + "/file";
      const blob = URL.createObjectURL(await (await request(path)).blob());
      setPreview({ blob, url: blob + "#page=" + (meta.page_number || meta.page || 1), page:meta.page_number || meta.page });
    } catch { setPreviewError("The original PDF is unavailable. The saved citation excerpt is still shown above."); }
  }
  async function verifyExcerpt(citationId) {
    try {
      const result = await api("/threads/" + threadId + "/answers/" + encodeURIComponent(answerId) +
        "/sources/" + citationId);
      setSourceState(current => ({...current,[citationId]:{excerpt:result.excerpt,available:result.available}}));
    } catch (e) {
      setSourceState(current => ({...current,[citationId]:{error:e.message}}));
    }
  }
  async function rate(rating, detail = "") {
    try {
      await api("/threads/"+threadId+"/feedback/"+encodeURIComponent(answerId), jsonBody({ rating, report: detail }, "PUT"));
      setSaved(rating); setReport(null);
    } catch (e) { onError(e.message); }
  }
  return <div className="answer-tools">
    {!!sources?.length && <details><summary>Sources ({sources.length})</summary>{sources.map((source, i) => {
      const m = source.metadata;
      const citationId = Number(m.citation_id || i + 1);
      const excerptState = sourceState[citationId];
      const externalUrl = /^https?:\/\//i.test(m.source_url || "") ? m.source_url : "";
      return <section key={m.chunk_id || m.document_id || i} id={"source-"+answerId+"-"+citationId}>
        <strong>[{citationId}] {m.source_file || "Source"}{externalUrl ? " · Website" : ` · ${m.source_file?.endsWith(".xlsx") ? "Sheet" : "Page"} ${m.page_number || m.page || 1}`}</strong>
        {m.section && <small className="source-section">{m.section}</small>}
        {externalUrl && <a href={externalUrl} target="_blank" rel="noopener noreferrer">Open source</a>}
        <p>{excerptState?.excerpt || source.content}</p>
        {m.document_id && !externalUrl && <button onClick={() => verifyExcerpt(citationId)}>Verify saved excerpt</button>}
        {excerptState?.error && <small role="status">Original source is unavailable; showing the saved answer excerpt.</small>}
        {excerptState?.available === false && <small role="status">This document is no longer indexed; the saved excerpt is retained.</small>}
        {m.document_id && !externalUrl && /\.pdf$/i.test(m.source_file || "") &&
          <button onClick={() => view(m)}>Open PDF at page {m.page_number || m.page}</button>}
      </section>;
    })}</details>}
    {previewError && <p role="status">{previewError}</p>}
    {preview && <div><button onClick={() => setPreview(null)}>Close PDF</button>
      <iframe title={"Source PDF at page "+preview.page} src={preview.url} className="pdf-preview" />
    </div>}
    {answerId && <div className="rating" aria-label="Answer feedback">
      {["helpful","unhelpful","incorrect"].map(r => <button key={r} aria-pressed={saved === r}
        onClick={() => r === "incorrect" ? setReport("") : rate(r)}>{r === "incorrect" ? "Report incorrect answer" : r}</button>)}
      {saved && <small role="status">Feedback saved</small>}
    </div>}
    {report !== null && <form onSubmit={e => {e.preventDefault(); rate("incorrect",report);}}>
      <input aria-label="What was incorrect?" placeholder="What was incorrect?" maxLength={2000} value={report} onChange={e => setReport(e.target.value)}/>
      <button>Send report</button><button type="button" onClick={() => setReport(null)}>Cancel</button></form>}
  </div>;
}

export function DocumentList({ docs, disabled, onDelete, onRetry, onReindex, selectedIds, onToggle }) {
  if (!docs.length) return null;
  const sizeLabel = (bytes) => Number.isFinite(bytes) && bytes >= 0
    ? `${(bytes / 1024 / 1024).toFixed(2)} MB · ` : "";
  return <details className="side-tool" open><summary>Documents ({docs.length})</summary>
    {docs.map(d => <div className={`doc-row ${d.status === "ready" ? "doc-ready" : `doc-${d.status}`}`} key={d.id}>{d.status === "ready" && <input type="checkbox" aria-label={"Use "+d.filename+" for retrieval"} checked={selectedIds == null || selectedIds.includes(d.id)} disabled={disabled} onChange={() => onToggle(d.id)} />}<div><strong>{d.filename}</strong>
      <small>{sizeLabel(d.size_bytes ?? d.file_size)}{d.status === "ready" ? "Ready · "+d.pages+" pages · "+d.chunks+" passages"+(d.needs_reindex ? " · migration required" : " · hybrid index") : d.status}{d.error && " · "+d.error}</small></div>
      {d.status === "failed" && <button disabled={disabled} onClick={() => onRetry(d.id)}>Retry</button>}
      {d.status === "ready" && d.needs_reindex && <button disabled={disabled} onClick={() => onReindex(d.id)}>Reindex</button>}
      <button disabled={disabled || d.status === "indexing"} aria-label={"Delete "+d.filename}
        onClick={() => { if (window.confirm("Delete "+d.filename+" from this conversation?")) onDelete(d.id); }}>×</button></div>)}
  </details>;
}

export function WorkspaceBadge() {
  return <>
    <div className="avatar">V</div>
    <div className="profile-copy"><strong>Workspace</strong><span>Personal account</span></div>
  </>;
}

export function Analytics() {
  const [stats,setStats] = useState(null);
  const [error,setError] = useState("");
  const [loading,setLoading] = useState(false);
  async function refresh(signal) {
    setLoading(true);
    setError("");
    try {setStats(await api("/analytics", signal ? {signal} : undefined));}
    catch (e) {if (e.name !== "AbortError") setError(e.message);}
    finally {setLoading(false);}
  }
  useEffect(() => {
    const controller = new AbortController();
    refresh(controller.signal);
    return () => controller.abort();
  }, []);
  const value = n => n == null ? "—" : Number(n.toFixed(2)).toLocaleString();
  return <section className="evaluation-section evaluation-analytics" aria-label="Workspace analytics">
    <div className="evaluation-section-heading"><h3>Workspace analytics</h3>
      <button type="button" className="evaluation-analytics-refresh" onClick={() => refresh()} disabled={loading}>{loading ? "Refreshing…" : "Refresh"}</button>
    </div>
    {error && <p className="evaluation-muted" role="alert">{error}</p>}
    {loading && !stats ? <p className="evaluation-muted">Loading workspace metrics…</p> : stats && <dl className="evaluation-analytics-grid">{Object.entries({
      Answers:stats.answers, "Mean latency (ms)":stats.latency_ms,"Input tokens":stats.input_tokens,
      "Output tokens":stats.output_tokens,"Est. USD":stats.estimated_usd,"Priced answers":stats.priced_answers,
      "Passages per answer":stats.passages,"Feedback received":stats.feedback,...stats.metrics
    }).map(([k,v])=><div key={k}><dt>{k}</dt><dd>{value(v)}</dd></div>)}</dl>}
  </section>;
}
