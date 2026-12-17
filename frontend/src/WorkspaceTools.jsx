import { useEffect, useRef, useState } from "react";
import { api, API_URL, googleSignIn, jsonBody, logout, request, saveSession } from "./client.js";

export function Sources({ sources, threadId, answerId, onError }) {
  const [preview, setPreview] = useState(null);
  const [saved, setSaved] = useState("");
  const [report, setReport] = useState(null);
  useEffect(() => () => { if (preview?.blob) URL.revokeObjectURL(preview.blob); }, [preview]);
  async function view(meta) {
    try {
      const blob = meta.resume ? null : URL.createObjectURL(await (await request(
        "/threads/" + threadId + "/documents/" + meta.document_id + "/preview?page=" + (meta.page || 1))).blob());
      setPreview({ blob, url: blob || (API_URL + "/api/resume#page=" + (meta.page || 1)), page:meta.page });
    } catch (e) { onError(e.message); }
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
      return <section key={i} id={"source-"+answerId+"-"+(i+1)}>
        <strong>[{i+1}] {m.source_file} · {m.source_file?.endsWith(".xlsx") ? "Sheet" : "Page"} {m.page || 1}</strong>
        <p>{source.content}</p>
        {(m.document_id || m.resume) && /\.pdf$/i.test(m.source_file) && <button onClick={() => view(m)}>Preview page {m.page}</button>}
      </section>;
    })}</details>}
    {preview && <div><button onClick={() => setPreview(null)}>Close PDF</button>
      {preview.blob ? <img alt={"Source PDF page "+preview.page} src={preview.url} className="pdf-page" /> :
        <iframe title="Source PDF preview" src={preview.url} className="pdf-preview" />}</div>}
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

export function DocumentList({ docs, disabled, onDelete, onRetry, onWebsite }) {
  const [url,setUrl] = useState("");
  return <details className="side-tool" open={docs.length ? true : undefined}><summary>Documents ({docs.length})</summary>
    {docs.map(d => <div className="doc-row" key={d.id}><div><strong>{d.filename}</strong>
      <small>{d.status === "ready" ? d.pages+" pages · "+d.chunks+" passages" : d.status}{d.error && " · "+d.error}</small></div>
      {d.status === "failed" && <button disabled={disabled} onClick={() => onRetry(d.id)}>Retry</button>}
      <button disabled={disabled || d.status === "indexing"} aria-label={"Delete "+d.filename}
        onClick={() => { if (window.confirm("Delete "+d.filename+" from this conversation?")) onDelete(d.id); }}>×</button></div>)}
    <form onSubmit={async e => { e.preventDefault(); if (await onWebsite(url)) setUrl(""); }}>
      <input aria-label="Website URL" type="url" placeholder="https://example.com" required value={url} onChange={e=>setUrl(e.target.value)}/>
      <button disabled={disabled}>Add website</button></form>
  </details>;
}

export function Account({ profile, onError }) {
  const [name,setName] = useState("");
  const [password,setPassword] = useState("");
  const [mode,setMode] = useState("login");
  const [options,setOptions] = useState({});
  useEffect(() => {
    const controller = new AbortController();
    api("/auth/options", {signal:controller.signal}).then(setOptions)
      .catch(error => { if (error.name !== "AbortError") onError(error.message); });
    return () => controller.abort();
  }, [onError]);
  async function startGuest() {
    try {
      saveSession(await api("/session",{method:"POST"}));
      window.location.reload();
    } catch (error) { onError(error.message); }
  }
  async function submit(e) {
    e.preventDefault();
    try {
      if (mode === "login") {
        saveSession(await api("/login",jsonBody({name,password})));
      } else await api("/account",jsonBody({name,password}));
      localStorage.removeItem("nova-thread-id");
      window.location.reload();
    } catch (error) { onError(error.message); }
  }
  return <details className="side-tool" open={!profile || undefined}><summary>{profile?.name || (profile ? "Guest workspace" : "Sign in")}</summary>
    {profile?.email && <p>{profile.email}</p>}
    {!profile && options.google && <button onClick={() => googleSignIn().catch(error => onError(error.message))}>Sign in with Google</button>}
    {!profile && options.guest && <button onClick={startGuest}>Start a guest session</button>}
    {profile && <button onClick={() => logout().catch(error => onError(error.message))}>Sign out</button>}
    {!profile?.name &&
    <form onSubmit={submit}><select aria-label="Account action" value={mode} onChange={e=>setMode(e.target.value)}>
      <option value="login">Existing username</option>{profile && <option value="register">Save this guest workspace</option>}</select>
      <input required aria-label="Username" placeholder="Username" value={name} onChange={e=>setName(e.target.value)} autoComplete="username"/>
      <input required minLength={8} type="password" aria-label="Password" placeholder="Password" value={password} onChange={e=>setPassword(e.target.value)} autoComplete={mode==="login"?"current-password":"new-password"}/>
      <button>{mode==="login"?"Sign in":"Create account"}</button></form>}
  </details>;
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
