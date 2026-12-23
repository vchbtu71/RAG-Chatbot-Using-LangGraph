import { useEffect, useRef, useState } from "react";
import { api, jsonBody, request } from "./client.js";
import { AlertCircle, Check, CheckCircle2, Copy, RotateCw, ThumbsDown, ThumbsUp } from "lucide-react";

export function GroundingStatus({ verified, sourceCount = 0 }) {
  if (verified === true && sourceCount > 0) return <div className="grounding-status grounding-verified" role="status"><CheckCircle2 size={15}/>Retrieved and verified evidence</div>;
  if (verified === true) return <div className="grounding-status grounding-no-docs" role="status"><CheckCircle2 size={15}/>No document sources used</div>;
  if (verified === false) return <div className="grounding-status grounding-unverified" role="status"><AlertCircle size={15}/>{sourceCount > 0 ? "Evidence could not be verified" : "No verified sources for this response"}</div>;
  return <div className="grounding-status grounding-unknown" role="status"><AlertCircle size={15}/>Grounding status unavailable</div>;
}

export function Sources({ sources, threadId, answerId, onError }) {
  const hasSources = Array.isArray(sources) && sources.length > 0;
  const [preview, setPreview] = useState(null);
  const [previewError, setPreviewError] = useState("");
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
  return <div className="answer-tools">
    <div className="source-citation-card" aria-label="Answer sources">
      <div className="source-citation-heading"><strong>Sources</strong>{hasSources && <nav aria-label="Jump to cited source">{sources.map((source, i) => {
        const citationId = Number(source.metadata?.citation_id || i + 1);
        return <a key={source.metadata?.chunk_id || citationId} href={"#source-"+answerId+"-"+citationId} aria-label={"Open source "+citationId}>[{citationId}]</a>;
      })}</nav>}</div>
      {!hasSources && <p className="source-empty">No document sources used for this response.</p>}
      {(sources || []).map((source, i) => {
      const m = source.metadata;
      const citationId = Number(m.citation_id || i + 1);
      const excerptState = sourceState[citationId];
      const externalUrl = /^https?:\/\//i.test(m.source_url || "") ? m.source_url : "";
      const filename = m.source_file || m.source_filename || m.filename || "Document source";
      const page = m.page_number ?? m.page;
      const location = externalUrl ? "Web source" : page != null ? `${/\.xlsx$/i.test(filename) ? "Sheet" : "Page"} ${page}` : "Page unavailable";
      return <details className="source-citation-row" key={m.chunk_id || m.document_id || i} id={"source-"+answerId+"-"+citationId}>
        <summary><span>{filename} · {location}</span><span aria-hidden="true">⌄</span></summary>
        {m.section && <small className="source-section">{m.section}</small>}
        {externalUrl && <a href={externalUrl} target="_blank" rel="noopener noreferrer">Open source</a>}
        <p>{excerptState?.excerpt || source.content}</p>
        {m.document_id && !externalUrl && <button onClick={() => verifyExcerpt(citationId)}>Verify saved excerpt</button>}
        {excerptState?.error && <small role="status">Original source is unavailable; showing the saved answer excerpt.</small>}
        {excerptState?.available === false && <small role="status">This document is no longer indexed; the saved excerpt is retained.</small>}
        {m.document_id && !externalUrl && /\.pdf$/i.test(filename) && page != null &&
          <button onClick={() => view(m)}>Open PDF at page {page}</button>}
      </details>;
    })}</div>
    {previewError && <p role="status">{previewError}</p>}
    {preview && <div><button onClick={() => setPreview(null)}>Close PDF</button>
      <iframe title={"Source PDF at page "+preview.page} src={preview.url} className="pdf-preview" />
    </div>}
  </div>;
}

export function AnswerActions({ answerId, threadId, content, onCopy, onRegenerate, canRegenerate, disabled, onError }) {
  const [saved, setSaved] = useState("");
  async function rate(rating) {
    try {
      await api("/threads/"+threadId+"/feedback/"+encodeURIComponent(answerId), jsonBody({ rating, report: "" }, "PUT"));
      setSaved(rating);
    } catch (error) { onError(error.message); }
  }
  return <div className="answer-action-bar" aria-label="Answer actions">
    <button type="button" onClick={() => onCopy(content)} aria-label="Copy answer" title="Copy answer"><Copy size={17}/></button>
    {canRegenerate && <button type="button" disabled={disabled} onClick={onRegenerate} aria-label="Regenerate answer" title="Regenerate answer"><RotateCw size={17}/></button>}
    {answerId && <>
      <button type="button" className={saved === "helpful" ? "feedback-selected" : ""} aria-pressed={saved === "helpful"} onClick={() => rate("helpful")} aria-label="Mark answer helpful" title="Helpful"><ThumbsUp size={17}/></button>
      <button type="button" className={saved === "unhelpful" ? "feedback-selected" : ""} aria-pressed={saved === "unhelpful"} onClick={() => rate("unhelpful")} aria-label="Mark answer unhelpful" title="Not helpful"><ThumbsDown size={17}/></button>
      {saved && <span className="feedback-confirmation" role="status"><Check size={13}/>Saved</span>}
    </>}
  </div>;
}

export function DocumentList({ docs, disabled, onDelete, onRetry, onReupload, onReindex, selectedIds, onToggle, title = "Documents" }) {
  if (!docs.length) return null;
  const sizeLabel = (bytes) => Number.isFinite(bytes) && bytes >= 0
    ? `${(bytes / 1024 / 1024).toFixed(2)} MB · ` : "";
  return <details className="side-tool" open><summary>{title} ({docs.length})</summary>
    {docs.map(d => <div className={`doc-row ${d.status === "ready" ? "doc-ready" : `doc-${d.status}`}`} key={d.id}>{d.status === "ready" && <input type="checkbox" aria-label={"Use "+d.filename+" for retrieval"} checked={selectedIds == null || selectedIds.includes(d.id)} disabled={disabled} onChange={() => onToggle(d.id)} />}<div><strong>{d.filename}</strong>
      <small>{sizeLabel(d.size_bytes ?? d.file_size)}{d.status === "ready" ? "Ready · "+d.pages+" pages · "+d.chunks+" passages"+(d.needs_reindex ? " · migration required" : " · hybrid index") : d.status === "indexing" ? (d.pages || d.chunks ? "Indexing - " + d.pages + " pages read - " + d.chunks + " passages indexed" : "Indexing - reading document") : d.status}{d.error && " · "+d.error}</small></div>
      {d.status === "failed" && (d.original_available === false
        ? <button disabled={disabled} onClick={() => onReupload(d.id)}>Re-upload</button>
        : <button disabled={disabled} onClick={() => onRetry(d.id)}>Retry</button>)}
      {d.status === "ready" && d.needs_reindex && <button disabled={disabled} onClick={() => onReindex(d.id)}>Reindex</button>}
      <button type="button" disabled={disabled || d.status === "cancel_requested"} aria-label={d.status === "cancel_requested" ? "Cancelling deletion of "+d.filename : "Delete "+d.filename}
        title={d.status === "cancel_requested" ? "Cancelling document indexing" : "Delete document"}
        onClick={() => onDelete(d.id)}>×</button></div>)}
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
