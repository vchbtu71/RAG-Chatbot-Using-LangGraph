import { useEffect, useRef, useState } from "react";
import { api, API_URL, initializeSession, jsonBody, streamAnswer } from "./client.js";
import { WorkspaceBadge, DocumentList, Sources, AnswerActions, GroundingStatus } from "./WorkspaceTools.jsx";
import ContextIQLogo from "./ContextIQLogo.jsx";
import ReactMarkdown from "react-markdown";
import "./workspace.css";
import remarkGfm from "remark-gfm";
import EvaluateAnswerButton from "./evaluation/components/EvaluateAnswerButton.jsx";
import EvaluationPanel from "./evaluation/components/EvaluationPanel.jsx";
import {
  ArrowDown,
  ArrowUp,
  ArrowUpRight,
  Download,
  Check,
  FileText,
  Files,
  Lightbulb,
  LoaderCircle,
  ListChecks,
  Menu,
  MessageSquare,
  Palette,
  PanelLeftClose,
  Paperclip,
  Plus,
  Square,
  X,
  Trash2,
} from "lucide-react";

const suggestions = [
  { title: "Summarize a document", prompt: "Summarize the uploaded document.", icon: FileText },
  { title: "Find key insights", prompt: "What are the key takeaways?", icon: ListChecks },
  { title: "Explain a concept", prompt: "Explain the main ideas in simple terms.", icon: Lightbulb },
];

const themes = [
  { id: "ember", name: "Ember Night", description: "Warm peach on black." },
  { id: "charcoal", name: "Charcoal & Gold", description: "Plain black with a gold accent." },
];

const PDF_UPLOAD_LIMIT_MB = Number(import.meta.env.VITE_MAX_PDF_SIZE_MB || 100);
const IMAGE_UPLOAD_LIMIT_MB = Number(import.meta.env.VITE_MAX_IMAGE_SIZE_MB || 10);

function normalizeAssistantMarkdown(content) {
  const markdown = typeof content === "string" ? content : String(content ?? "");
  return markdown.replace(/<br\s*\/?>/gi, (tag, offset, source) => {
    const lineStart = source.lastIndexOf("\n", offset) + 1;
    const nextLineBreak = source.indexOf("\n", offset);
    const lineEnd = nextLineBreak < 0 ? source.length : nextLineBreak;
    const line = source.slice(lineStart, lineEnd);

    // Keep generated table rows intact; use a readable separator within the cell.
    return /^\s*\|.*\|\s*$/.test(line) ? " · " : "\n\n";
  });
}

function citePassages(answerId, count) {
  return () => (tree) => {
    function visit(node) {
      if (!node.children || node.type === "link") return;
      node.children = node.children.flatMap(child => {
        if (child.type !== "text") {
          visit(child);
          return [child];
        }
        return child.value.split(/(\[\d+\])/).filter(Boolean).map(text => {
          const number = Number(text.slice(1,-1));
          if (!/^\[\d+\]$/.test(text) || number < 1 || number > count) return {type:"text",value:text};
          return {type:"link",url:"#source-"+answerId+"-"+number,children:[{type:"text",value:text}]};
        });
      });
    }
    visit(tree);
  };
}

function uploadSizeError(file) {
  const extension = file.name.split(".").pop()?.toLowerCase();
  const pdf = extension === "pdf";
  const image = ["png", "jpg", "jpeg", "webp"].includes(extension);
  const limit = pdf ? PDF_UPLOAD_LIMIT_MB * 1024 * 1024 : image ? IMAGE_UPLOAD_LIMIT_MB * 1024 * 1024 : 25 * 1024 * 1024;
  if (file.size <= limit) return "";
  return pdf ? `PDF files must be ${PDF_UPLOAD_LIMIT_MB} MiB or smaller.` : image
    ? `Image files must be ${IMAGE_UPLOAD_LIMIT_MB} MiB or smaller.`
    : "Supported documents must be 25 MiB or smaller.";
}

function App() {
  return <WorkspaceApp />;
}

function WorkspaceApp() {
  const [threads, setThreads] = useState([]);
  const [threadId, setThreadId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [evaluationAnswer, setEvaluationAnswer] = useState(null);
  const [draft, setDraft] = useState("");
  const [queuedQuestion, setQueuedQuestion] = useState("");
  const queuedRef = useRef("");
  const retrySubmissionRef = useRef(null);
  const streamController = useRef(null);
  const [docs, setDocs] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState(null);
  const [profile, setProfile] = useState(null);
  const [model, setModel] = useState("");
  const [activity, setActivity] = useState("");
  const [agentEvents, setAgentEvents] = useState([]);
  const [partial, setPartial] = useState("");
  const [loading, setLoading] = useState(true);
  const navigation = useRef(0);
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadItems, setUploadItems] = useState([]);
  const [uploadClock, setUploadClock] = useState(Date.now());
  const [error, setError] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [fileInputKey, setFileInputKey] = useState(0);
  const [reuploadTargetId, setReuploadTargetId] = useState(null);
  const [theme, setTheme] = useState(() => {
    const saved = localStorage.getItem("nova-theme");
    return themes.some((option) => option.id === saved) ? saved : "ember";
  });
  const [themeOpen, setThemeOpen] = useState(false);
  const bottomRef = useRef(null);
  const textareaRef = useRef(null);
  const fileInputRef = useRef(null);
  const themeMenuRef = useRef(null);

  useEffect(() => {
    let active = true;
    function clearWorkspace() {
      ++navigation.current;
      setProfile(null); setThreads([]); setThreadId(null); setMessages([]);
      setDocs([]); setEvaluationAnswer(null); setDraft(""); setPartial(""); setActivity("");
      // Drop outstanding fetches and streams before another workspace can load.
      window.location.reload();
    }
    window.addEventListener("contextiq-session-expired", clearWorkspace);
    initializeSession().then(() => api("/profile")).then(async (user) => {
      const list = await api("/threads");
      if (!active) return;
      setThreads(list); setProfile(user); setModel(user.models[0]);
      const saved = sessionStorage.getItem("nova-thread-id");
      if (list.some(t => t.id === saved)) await openThread(saved);
    }).catch(e => { if (active && e.status !== 401) setError(e.message); }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; window.removeEventListener("contextiq-session-expired", clearWorkspace); };
  }, []);

  useEffect(() => {
    if (threadId) sessionStorage.setItem("nova-thread-id", threadId);

  }, [threadId]);

  const pending = docs.some(d => ["queued","indexing"].includes(d.status));
  useEffect(() => {
    if (!uploadItems.some(item => !["ready", "failed"].includes(item.status))) return;
    const timer = setInterval(() => setUploadClock(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [uploadItems]);

  useEffect(() => {
    setUploadItems(items => items.map(item => {
      if (["ready", "failed"].includes(item.status)) return item;
      const doc = docs.find(entry => entry.id === item.docId) || docs.find(entry => entry.filename === item.name);
      if (doc?.status === "ready") return {...item,status:"ready",completedAt:Date.now()};
      if (doc?.status === "failed") return {...item,status:"failed",error:doc.error,completedAt:Date.now()};
      if (doc?.status === "indexing" || doc?.status === "queued") return {...item,status:doc.status,docId:doc.id};
      return item;
    }));
  }, [docs]);

  function toggleDocument(id) {
    setSelectedDocIds(current => {
      const base = current ?? docs.filter(doc => doc.status === "ready").map(doc => doc.id);
      return base.includes(id) ? base.filter(item => item !== id) : [...base, id];
    });
  }
  useEffect(() => {
    if (!pending || !threadId) return;
    let active = true;
    const interval = setInterval(() => api("/threads/"+threadId+"/documents").then(list => {
      if (active) setDocs(list);
    }).catch(e => { if (active) setError(e.message); }), 1500);
    return () => { active = false; clearInterval(interval); };
  }, [threadId,pending]);

  useEffect(() => {
    const queued = queuedRef.current;
    if (!queued || loading || !profile || busy) return;
    if (queued.threadId && queued.threadId !== threadId) {
      queuedRef.current = null;
      setQueuedQuestion("");
      return;
    }
    const attachments = queued.uploadKeys.map(key => uploadItems.find(item => item.uploadKey === key));
    if (attachments.some(item => !item)) {
      if (uploading) return;
      queuedRef.current = null; setQueuedQuestion(""); setDraft(queued.prompt);
      setError("A required upload was removed before it became ready. Attach it again and retry.");
      return;
    }
    const failedUpload = attachments.find(item => item.status === "failed" && !item.docId);
    if (failedUpload) {
      queuedRef.current = null; setQueuedQuestion(""); setDraft(queued.prompt);
      setError(`Upload failed for ${failedUpload.name}. Retry or re-upload it before asking.`);
      return;
    }
    if (attachments.some(item => !item.docId)) return;
    const documentIds = [...new Set([...queued.documentIds, ...attachments.map(item => item.docId)])];
    const required = documentIds.map(id => docs.find(doc => doc.id === id));
    if (required.some(doc => !doc)) {
      if (uploading) return;
      queuedRef.current = null; setQueuedQuestion(""); setDraft(queued.prompt);
      setError("A required document is no longer available in this conversation. Select or attach it again.");
      return;
    }
    const activeReuploads = new Set(uploadItems.filter(item => item.docId && item.status === "uploading").map(item => item.docId));
    const failed = required.find(doc => doc.status === "failed" && !activeReuploads.has(doc.id));
    if (failed) {
      setError(`${failed.filename} failed to index. Retry or re-upload it before asking.`);
      return;
    }
    if (required.some(doc => ["queued", "indexing"].includes(doc.status) || activeReuploads.has(doc.id))) return;
    const unavailable = required.find(doc => doc.status !== "ready");
    if (unavailable) {
      queuedRef.current = null; setQueuedQuestion(""); setDraft(queued.prompt);
      setError(`${unavailable.filename} is unavailable. Refresh the document list and try again.`);
      return;
    }
    if (!documentIds.length) {
      queuedRef.current = null; setQueuedQuestion(""); setDraft(queued.prompt);
      setError("No required document was accepted. Re-upload the file before asking.");
      return;
    }
    queuedRef.current = null;
    setQueuedQuestion("");
    void sendMessage(queued.prompt, {documentIds});
  }, [loading, profile, busy, threadId, uploadItems, uploading, docs]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, busy]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("nova-theme", theme);
  }, [theme]);

  useEffect(() => {
    if (!themeOpen) return undefined;
    function closeOnOutsideClick(event) {
      if (!themeMenuRef.current?.contains(event.target)) setThemeOpen(false);
    }
    function closeOnEscape(event) {
      if (event.key === "Escape") setThemeOpen(false);
    }
    document.addEventListener("pointerdown", closeOnOutsideClick);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOnOutsideClick);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [themeOpen]);


  async function openThread(id) {
    const version = ++navigation.current;
    queuedRef.current = null; setQueuedQuestion("");
    retrySubmissionRef.current = null;
    setUploadItems([]);
    setLoading(true); setEvaluationAnswer(null); setError(""); setSidebarOpen(false);
    try {
      const data = await api("/threads/"+id);
      if (version === navigation.current) {
        setThreadId(id); setMessages(data.messages); setDocs(data.documents || []); setDraft(""); setSelectedDocIds(null);
      }
    } catch (e) { setError(e.message); }
    finally { if (version === navigation.current) setLoading(false); }
  }

  function newThread() {
    ++navigation.current;
    queuedRef.current = null; setQueuedQuestion("");
    retrySubmissionRef.current = null;
    setUploadItems([]);
    setThreadId(null); sessionStorage.removeItem("nova-thread-id");
    setMessages([]); setDocs([]); setSelectedDocIds(null); setEvaluationAnswer(null);
    setDraft(""); setError(""); setSidebarOpen(false);
  }

  async function ensureThread() {
    if (threadId) return threadId;
    const thread = await api("/threads", {method:"POST"});
    setThreadId(thread.id); setThreads(list => [thread,...list]);
    return thread.id;
  }

  async function deleteThread(id, title) {
    if (!window.confirm(`Delete "${title}"?`)) return;
    setLoading(true);
    try {
      await api("/threads/"+id, {method:"DELETE"});
      setThreads(list => list.filter(t => t.id !== id));
      if (threadId === id) newThread();
    } catch (e) {setError(e.message);}
    finally {setLoading(false);}
  }

  async function attach(files) {
    const oversized = files.find(file => uploadSizeError(file));
    if (oversized) {
      const message = uploadSizeError(oversized);
      setUploadItems(files.map(file => ({name:file.name,size:file.size,started:Date.now(),status:"failed",
        error:uploadSizeError(file) || message})));
      setError(message);
      return false;
    }
    setUploading(true); setError("");
    const local = files.map((file,index) => ({uploadKey:`${Date.now()}-${index}-${Math.random().toString(36).slice(2)}`,
      name:file.name,size:file.size,started:Date.now(),status:"uploading"}));
    setUploadItems(local); setUploadClock(Date.now());
    let id;
    try {
      id = await ensureThread();
      for (const [index,file] of files.entries()) {
        const form = new FormData(); form.append("file",file);
        const accepted = await api("/threads/"+id+"/documents",{method:"POST",body:form});
        local[index] = {...local[index],docId:accepted.id,status:"queued"};
        setUploadItems([...local]);
      }
      return true;
    } catch(e) {
      setUploadItems(local.map(item => item.docId ? item : {...item,status:"failed",error:e.message}));
      setError(e.message); return false;
    }
    finally {
      try { if(id) setDocs(await api("/threads/"+id+"/documents")); }
      catch(e) {setError(e.message);}
      setUploading(false); setFileInputKey(k=>k+1);
    }
  }

  async function deleteDoc(id) {
    const removing = docs.find(doc => doc.id === id);
    if (!removing) return;
    const wasSelected = selectedDocIds == null || selectedDocIds.includes(id);
    // Hide the row immediately; an indexing cancellation is acknowledged with
    // HTTP 202 and may take the worker a moment to finish vector cleanup.
    setDocs(list => list.filter(doc => doc.id !== id));
    setSelectedDocIds(current => current?.filter(selected => selected !== id) ?? null);
    try {
      await api("/threads/"+threadId+"/documents/"+id,{method:"DELETE"});
    } catch(e) {
      setDocs(list => list.some(doc => doc.id === id) ? list : [...list, removing]);
      if (wasSelected) setSelectedDocIds(current => current == null ? current : [...new Set([...current,id])]);
      setError(e.message);
    }
  }

  async function retryDoc(id) {
    setError("");
    try {
      await api("/threads/"+threadId+"/documents/"+id+"/retry",{method:"POST"});
      setDocs(await api("/threads/"+threadId+"/documents"));
    } catch(e) {setError(e.message);}
  }

  function chooseReplacement(id) {
    setReuploadTargetId(id);
    fileInputRef.current?.click();
  }

  async function reuploadDoc(id, file) {
    const sizeError = uploadSizeError(file);
    if (sizeError) { setError(sizeError); return; }
    setUploading(true); setError("");
    const local = {name:file.name,size:file.size,started:Date.now(),status:"uploading",docId:id};
    setUploadItems([local]); setUploadClock(Date.now());
    try {
      const form = new FormData(); form.append("file",file);
      const accepted = await api("/threads/"+threadId+"/documents/"+id+"/reupload",{method:"POST",body:form});
      setUploadItems([{...local,docId:accepted.id,status:"queued"}]);
    } catch(e) {
      setUploadItems([{...local,status:"failed",error:e.message}]); setError(e.message);
    } finally {
      try { setDocs(await api("/threads/"+threadId+"/documents")); }
      catch(e) {setError(e.message);}
      setUploading(false); setReuploadTargetId(null); setFileInputKey(k=>k+1);
    }
  }

  async function reindexDoc(id) {
    try {
      await api("/threads/"+threadId+"/documents/"+id+"/reindex",{method:"POST"});
      setDocs(await api("/threads/"+threadId+"/documents"));
    } catch(e) {setError(e.message);}
  }

  async function sendMessage(text = draft, options = {}) {
    const prompt = text.trim();
    if (!prompt || locked) return;
    if (queuedRef.current) return;
    const retrySubmission = !options.regenerate && retrySubmissionRef.current?.prompt === prompt
      ? retrySubmissionRef.current : null;
    if (retrySubmissionRef.current && !retrySubmission) retrySubmissionRef.current = null;
    const selectedScope = retrySubmission?.documentIds ?? options.documentIds ?? selectedDocIds ?? docs.filter(doc => doc.status === "ready").map(doc => doc.id);
    const attachedItems = uploadItems.filter(item => {
      if (!item.docId) return item.status === "uploading";
      const doc = docs.find(entry => entry.id === item.docId);
      return !(selectedDocIds !== null && doc?.status === "ready" && !selectedDocIds.includes(item.docId));
    });
    const failedUpload = uploadItems.find(item => item.status === "failed" && !item.docId);
    if (failedUpload) {
      setError(`Upload failed for ${failedUpload.name}. Retry or re-upload it before asking.`);
      return;
    }
    const documentIds = retrySubmission?.documentIds
      ?? [...new Set([...selectedScope, ...attachedItems.map(item => item.docId).filter(Boolean)])];
    const uploadKeys = attachedItems.filter(item => !item.docId).map(item => item.uploadKey);
    const required = documentIds.map(id => docs.find(doc => doc.id === id));
    const activeReuploads = new Set(uploadItems.filter(item => item.docId && item.status === "uploading").map(item => item.docId));
    const failedDocument = required.find(doc => doc?.status === "failed" && !activeReuploads.has(doc.id));
    if (failedDocument) {
      setError(`${failedDocument.filename} failed to index. Retry or re-upload it before asking.`);
      return;
    }
    if (uploadKeys.length || (uploading && required.some(doc => !doc)) ||
        required.some(doc => doc && (["queued", "indexing"].includes(doc.status) || activeReuploads.has(doc.id)))) {
      queuedRef.current = {prompt, documentIds, uploadKeys, threadId};
      setQueuedQuestion(prompt);
      setDraft("");
      setError("");
      return;
    }
    const missingDocument = required.find(doc => !doc);
    if (missingDocument) {
      setError("A selected document is no longer available in this conversation. Refresh the document list and retry.");
      return;
    }
    const unavailableDocument = required.find(doc => doc.status !== "ready");
    if (unavailableDocument) {
      setError(`${unavailableDocument.filename} is unavailable. Refresh or re-upload it before asking.`);
      return;
    }
    if (!options.regenerate) {
      // A completed upload card is only a composer attachment status. Keep
      // in-flight and failed cards visible, while the ready document remains
      // available in this chat's Documents menu for retrieval and citations.
      setUploadItems(items => items.filter(item => {
        const doc = docs.find(entry => entry.id === item.docId) || docs.find(entry => entry.filename === item.name);
        return ["uploading", "queued", "indexing", "failed"].includes(doc?.status || item.status);
      }));
    }
    setError(""); if (!options.regenerate) setDraft(""); setBusy(true); setPartial(""); setActivity("Starting"); setAgentEvents([]);
    const submissionId = retrySubmission?.submissionId
      || globalThis.crypto?.randomUUID?.()
      || `${Date.now()}-${Math.random().toString(36).slice(2)}`;
    try {
      const id = await ensureThread();
      if (!options.regenerate) setMessages(current => current.at(-1)?.role === "user"
        && current.at(-1)?.submission_id === submissionId
        ? current
        : [...current,{role:"user",content:prompt,submission_id:submissionId}]);
      streamController.current = new AbortController();
      const result = await streamAnswer("/threads/"+id+"/messages",{message:prompt,model,document_ids:documentIds,
        submission_id:submissionId,regenerate:Boolean(options.regenerate)}, event => {
        if (event.type === "token") setPartial(s=>s+event.value);
        if (event.type === "reset_tokens") setPartial("");
        if (event.type === "activity") setActivity(event.value);
        if (event.type === "node") setAgentEvents(list => [...list.slice(-99), event.value]);
        if (event.type === "node") setActivity(`${String(event.value?.node || "Agent step").replaceAll("_", " ")} · ${event.value?.status || "running"}`);
      }, streamController.current?.signal);
      setMessages(list=>options.regenerate
        ? [...list.slice(0,-1),{...result,role:"assistant",content:result.answer}]
        : [...list,{...result,role:"assistant",content:result.answer}]);
      if (!options.regenerate && retrySubmissionRef.current?.submissionId === submissionId) retrySubmissionRef.current = null;
      setThreads(await api("/threads"));
    } catch (e) {
      if (!options.regenerate) retrySubmissionRef.current = {prompt,documentIds,submissionId};
      if (e.name === "AbortError") {
        if (!options.regenerate) {
          setDraft(prompt);
          setMessages(current => current.at(-1)?.role === "user" && current.at(-1)?.content === prompt ? current.slice(0, -1) : current);
        }
      } else {setError(e.message); if (!options.regenerate) setDraft(prompt);}
    }
    finally {streamController.current = null;setBusy(false); setPartial(""); setActivity("");}
  }

  function cancelQueuedQuestion() {
    const prompt = queuedRef.current?.prompt || queuedQuestion;
    queuedRef.current = null;
    setQueuedQuestion("");
    setDraft(prompt);
    setError("");
  }

  function stopStream() { streamController.current?.abort(); }
  async function copyAnswer(text) {
    try { await navigator.clipboard.writeText(text); }
    catch { setError("Could not copy the answer. Check clipboard permission."); }
  }
  function regenerateLatest() {
    if (busy) return;
    const last = messages.at(-1);
    const question = last?.role === "assistant" ? messages.at(-2) : last;
    if (question?.role !== "user") return;
    void sendMessage(question.content, {regenerate:true});
  }

  const locked = loading || !profile;
  function handleComposerKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  }

  const isEmpty = messages.length === 0;
  const isMobileLayout = Boolean(window.matchMedia?.("(max-width: 760px)").matches);
  const sidebarExpanded = isMobileLayout ? sidebarOpen : !sidebarCollapsed;
  const themePopover = (
    <div className="theme-popover" role="dialog" aria-label="Choose a theme">
      <div className="theme-popover-heading">Theme</div>
      <div className="theme-options" role="radiogroup" aria-label="Color themes">
        {themes.map((option) => (
          <button
            key={option.id}
            className={`theme-option ${theme === option.id ? "theme-option-selected" : ""}`}
            role="radio"
            aria-checked={theme === option.id}
            onClick={() => {
              setTheme(option.id);
              setThemeOpen(false);
            }}
          >
            <span className={`theme-swatch swatch-${option.id}`} aria-hidden="true">
              <i /><i /><i />
            </span>
            <span className="theme-option-copy">
              <strong>{option.name}</strong>
              <span>{option.description}</span>
            </span>
            {theme === option.id && <Check className="theme-check" size={19} strokeWidth={2.6} />}
          </button>
        ))}
      </div>
    </div>
  );

  return (
    <div className={`app-shell ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}>
      {sidebarOpen && <button className="mobile-scrim" aria-label="Close menu" onClick={() => setSidebarOpen(false)} />}
      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <div className="brand-row">
          <button className="brand-home" disabled={locked} onClick={newThread} title="Go to home" aria-label="ContextIQ home">
            <ContextIQLogo className="sidebar-contextiq-logo" iconSize={30} />
          </button>
          <button className="icon-button sidebar-close" aria-label="Close menu" onClick={() => setSidebarOpen(false)}><X size={18} /></button>
        </div>

        <button className="new-chat" disabled={locked} onClick={newThread}>
          <Plus size={17} /> <span>New conversation</span>
        </button>

        <div className="sidebar-label">YOUR WORKSPACE</div>
        <div className="sidebar-nav-item active"><MessageSquare size={16} /><span>Conversations</span></div>
        <div className="history-heading">
          <span>Recent</span><span className="history-count">{threads.length}</span>
        </div>
        <div className="thread-list">
          {threads.length === 0 ? (
            <div className="empty-history">Your conversations will appear here.</div>
          ) : threads.map((thread) => (
            <div className="thread-row" key={thread.id}>
              <button
                className={`thread-item ${thread.id === threadId ? "selected" : ""}`}
                title={thread.title}
                disabled={locked} onClick={() => openThread(thread.id)}
              >
                <MessageSquare size={15} />
                <span>{thread.title}</span>
              </button>
              <button
                className="thread-delete"
                type="button"
                title={`Delete ${thread.title}`}
                aria-label={`Delete ${thread.title}`}
                disabled={locked} onClick={() => deleteThread(thread.id, thread.title)}
              >
                <Trash2 size={14} />
              </button>
            </div>
          ))}
        </div>

        <div className="sidebar-actions">
          <a
            className="sidebar-action"
            href="https://github.com/vchbtu71"
            target="_blank"
            rel="noreferrer"
          >
            <svg className="github-mark" viewBox="0 0 24 24" width="18" height="18" fill="currentColor" aria-hidden="true">
              <path d="M12 .9a11.1 11.1 0 0 0-3.51 21.63c.56.1.76-.24.76-.54v-2.1c-3.1.67-3.76-1.32-3.76-1.32-.5-1.28-1.23-1.62-1.23-1.62-1.01-.69.08-.68.08-.68 1.12.08 1.7 1.15 1.7 1.15.99 1.69 2.6 1.2 3.24.92.1-.72.39-1.2.7-1.48-2.47-.28-5.07-1.24-5.07-5.5 0-1.22.44-2.22 1.15-3-.12-.28-.5-1.42.11-2.96 0 0 .94-.3 3.05 1.15a10.6 10.6 0 0 1 5.55 0c2.11-1.45 3.05-1.15 3.05-1.15.61 1.54.23 2.68.11 2.96.72.78 1.15 1.78 1.15 3 0 4.27-2.6 5.21-5.08 5.49.4.35.75 1.02.75 2.06v3.08c0 .3.2.65.77.54A11.1 11.1 0 0 0 12 .9Z" />
            </svg>
            <span>GitHub</span>
          </a>
          <a
            className="sidebar-action"
            href="https://www.linkedin.com/in/vchbtu71/"
            target="_blank"
            rel="noreferrer"
          >
            <svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor" aria-hidden="true">
              <path d="M20.45 20.45h-3.56v-5.57c0-1.33-.02-3.04-1.85-3.04-1.85 0-2.13 1.44-2.13 2.94v5.67H9.35V9h3.42v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.26 2.37 4.26 5.46v6.28ZM5.34 7.43a2.06 2.06 0 1 1 0-4.12 2.06 2.06 0 0 1 0 4.12ZM7.12 20.45H3.56V9h3.56v11.45ZM22.22 0H1.77C.79 0 0 .77 0 1.72v20.56C0 23.23.79 24 1.77 24h20.45c.98 0 1.78-.77 1.78-1.72V1.72C24 .77 23.2 0 22.22 0Z" />
            </svg>
            <span>LinkedIn</span>
          </a>
          <a className="sidebar-action" href={`${API_URL}/api/resume`} download>
            <Download size={18} />
            <span>Download resume</span>
          </a>
        </div>

        <div className="sidebar-footer">
          <WorkspaceBadge />
          <span className="online-dot" />
        </div>
      </aside>

      <div className={`chat-workspace ${evaluationAnswer ? "chat-workspace-evaluating" : ""}`}>
      <main className="main-panel">
        <header className="topbar">
          <button className="icon-button menu-toggle" aria-label={sidebarExpanded ? "Hide workspace sidebar" : "Show workspace sidebar"} aria-expanded={sidebarExpanded} onClick={() => {
            if (isMobileLayout) setSidebarOpen(true);
            else setSidebarCollapsed(value => !value);
          }}>{sidebarCollapsed ? <Menu size={19} /> : <PanelLeftClose size={19} />}</button>
          <div className="topbar-right">
            {threadId && <details className="chat-documents-menu">
              <summary aria-label={`View documents in this chat (${docs.length})`} title="Documents in this chat"><Files size={16}/><span>Documents</span><b>{docs.length}</b></summary>
              <div className="chat-documents-popover">
                {docs.length ? <DocumentList docs={docs} disabled={locked} onDelete={deleteDoc} onRetry={retryDoc} onReupload={chooseReplacement} onReindex={reindexDoc} selectedIds={selectedDocIds} onToggle={toggleDocument} title="Files in this chat" /> : <p className="chat-documents-empty">No documents have been uploaded to this chat.</p>}
              </div>
            </details>}
            <div className="assistant-provider" aria-label="AI assistant using Groq">
              <span className="status-dot" aria-hidden="true" />
              <span>AI assistant</span>
              <span className="topbar-model">· Groq</span>
            </div>
            <div className="theme-control" ref={themeMenuRef}>
              <button
                className={`theme-trigger ${themeOpen ? "theme-trigger-open" : ""}`}
                onClick={() => setThemeOpen((open) => !open)}
                aria-label="Choose theme"
                aria-expanded={themeOpen}
                aria-haspopup="dialog"
              >
                <Palette size={19} strokeWidth={1.8} />
              </button>
              {themeOpen && themePopover}
            </div>
          </div>
        </header>

        <section className={`conversation ${isEmpty ? "conversation-empty" : ""}`}>
          {isEmpty ? (
            <div className="welcome-block">
              <div className="welcome-eyebrow"><span className="eyebrow-line" /> YOUR AI WORKSPACE <span className="eyebrow-line" /></div>
              <h1>Ideas start<br /><span>with a question.</span></h1>
              <p className="welcome-copy">A clear space to think, explore, and get things done.<br />Bring a document or start with a simple question.</p>
              <div className="suggestion-grid">
                {suggestions.map((item, index) => (
                  <button className="suggestion-card" key={item.title} disabled={locked} onClick={() => sendMessage(item.prompt)}>
                    <span className={`suggestion-icon icon-${index}`}><item.icon size={16} strokeWidth={1.9} /></span>
                    <span className="suggestion-title">{item.title}</span>
                    <span className="suggestion-go"><ArrowUpRight size={13} /></span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message, index) => (
                <article className={`message-row ${message.role}`} key={`${index}-${message.role}`}>
                  <div className={`message-avatar ${message.role === "assistant" ? "assistant-avatar" : "user-avatar"}`}>
                    {message.role === "assistant" ? <ContextIQLogo className="assistant-message-logo" iconSize={22} showName={false} /> : "V"}
                  </div>
                  <div className="message-body">
                    <div className="message-author">{message.role === "assistant" ? "ContextIQ" : "You"}</div>
                    {message.role === "assistant" ? (
                      <div className="message-content assistant-markdown">
                        <ReactMarkdown remarkPlugins={[remarkGfm, citePassages(message.answer_id,message.sources?.length || 0)]}
                          disallowedElements={["img"]} components={{a: ({node,href,...props}) =>
                            <a {...props} href={href} onClick={() => {
                              if (href?.startsWith("#source-")) {
                                const details = document.getElementById(href.slice(1))?.closest("details");
                                if (details) details.open = true;
                              }
                            }} />
                          }}>
                          {normalizeAssistantMarkdown(message.content)}
                        </ReactMarkdown>
                      </div>
                    ) : (
                      <div className="message-content">{message.content}</div>
                    )}
                    {message.role === "assistant" && <GroundingStatus verified={message.grounding_valid} sourceCount={message.sources?.length || 0} />}
                    {message.role === "assistant" && <Sources sources={message.sources} threadId={threadId} answerId={message.answer_id} onError={setError} />}
                    {message.role === "assistant" && <AnswerActions answerId={message.answer_id} threadId={threadId} content={message.content} onCopy={copyAnswer} onRegenerate={regenerateLatest} canRegenerate={index === messages.length-1} disabled={busy} onError={setError} />}
                    {message.role === "assistant" && (
                      <EvaluateAnswerButton
                        answerId={message.answer_id}
                        onClick={() => setEvaluationAnswer({ answer_id: message.answer_id, content: message.content })}
                      />
                    )}
                  </div>
                </article>
              ))}
              {busy && (
                <article className="message-row assistant">
                  <div className="message-avatar assistant-avatar"><ContextIQLogo className="assistant-message-logo" iconSize={22} showName={false} /></div>
                  <div className="message-body"><div className="message-author">ContextIQ</div>{partial && <div className="message-content">{partial}</div>}{agentEvents.length > 0 && <details><summary>Agent activity</summary>{agentEvents.map((event, index) => <div key={index}>{String(event.node).replaceAll("_", " ")} · {event.status}{event.duration_ms != null ? ` · ${event.duration_ms} ms` : ""}</div>)}</details>}<div className="thinking" role="status"><span /><span /><span /><em>{activity}</em></div></div>
                </article>
              )}
              <div ref={bottomRef} />
            </div>
          )}
        </section>

        <div className="composer-area">
          {busy && <button className="stream-stop" type="button" onClick={stopStream}><Square size={13}/>Stop response</button>}
          {uploadItems.map((item, index) => {
            const doc = docs.find(entry => entry.id === item.docId) || docs.find(entry => entry.filename === item.name);
            const stage = item.status === "failed" || doc?.status === "failed" ? "Failed" : item.status === "ready" || doc?.status === "ready" ? "Ready" : item.status === "uploading" ? "Uploading" : item.status === "indexing" || doc?.status === "indexing" ? "Indexing" : item.status === "queued" || doc?.status === "queued" ? "Queued" : "Accepted; checking status";
            const progress = stage === "Indexing" && doc
              ? (doc.pages || doc.chunks ? ` - ${doc.pages} pages read - ${doc.chunks} passages indexed` : " - reading document")
              : "";
            return <article className="processing-card" role="status" key={item.name+index}>
              <div className="processing-head"><FileText size={20}/><div><strong>{item.name}</strong><span>{(item.size/1024/1024).toFixed(2)} MB · {stage}{progress}</span></div>
                {stage === "Failed" && doc?.id && (doc.original_available === false
                  ? <button type="button" onClick={() => chooseReplacement(doc.id)}>Re-upload</button>
                  : <button type="button" onClick={() => retryDoc(doc.id)}>Retry</button>)}
                {uploading && <button type="button" aria-label={"Dismiss "+item.name} onClick={() => setUploadItems(items => items.filter((_,i)=>i!==index))}><X size={17}/></button>}
              </div>
              {stage === "Failed" && <p>{item.error || doc?.error || "Upload or indexing failed."}</p>}
            </article>;
          })}
          {pending && !uploadItems.length && <div className="document-pill" role="status">Documents are indexing. You can ask questions while processing continues.</div>}
          {queuedQuestion && <div className="document-pill" role="status">Waiting for document indexing... Queued question: “{queuedQuestion}” <button type="button" onClick={cancelQueuedQuestion}>Cancel</button></div>}
          {error && <div className="error-banner"><span>{error}</span><button onClick={() => setError("")} aria-label="Dismiss error"><X size={15} /></button></div>}
          <div className="composer">
            <textarea
              ref={textareaRef}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={handleComposerKeyDown}
              placeholder="Message ContextIQ…"
              rows={1}
              aria-label="Message ContextIQ"
              disabled={locked}
            />
            <div className="composer-toolbar">
              <div className="composer-tools">
                <label className={`attach-button ${busy ? "disabled" : ""}`} title="Attach documents">
                  <Paperclip size={16} />
                  <input
                    key={fileInputKey}
                    ref={fileInputRef}
                    type="file"
                    multiple accept=".pdf,.docx,.xlsx,.csv,.jpg,.jpeg,.png,.webp,.txt,.md,.html,.htm"
                    disabled={locked}
                    aria-label="Attach documents" onChange={(event) => {
                      const files = Array.from(event.target.files || []);
                      const targetId = reuploadTargetId;
                      setReuploadTargetId(null);
                      if (targetId) { if (files[0]) void reuploadDoc(targetId, files[0]); }
                      else void attach(files);
                    }}
                  />
                </label>
                <span className="composer-hint">PDF up to {PDF_UPLOAD_LIMIT_MB} MB | Images up to {IMAGE_UPLOAD_LIMIT_MB} MB</span>
              </div>
              <button className="send-button" onClick={() => sendMessage()} disabled={locked || Boolean(queuedQuestion) || !draft.trim()} aria-label="Send message">
                {busy ? <LoaderCircle size={17} className="spin" /> : <ArrowUp size={18} />}
              </button>
            </div>
          </div>
          <div className="composer-disclaimer">ContextIQ can make mistakes. Verify important information.</div>
        </div>
        <button className="scroll-bottom" aria-label="Scroll to latest" onClick={() => bottomRef.current?.scrollIntoView({ behavior: "smooth" })}><ArrowDown size={15} /></button>
      </main>
      {evaluationAnswer && (
        <EvaluationPanel
          key={`${threadId}:${evaluationAnswer.answer_id}`}
          answer={evaluationAnswer}
          conversationId={threadId}
          onClose={() => setEvaluationAnswer(null)}
        />
      )}
      </div>
    </div>
  );
}

export default App;
export { WorkspaceApp };
