import React from "react";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App, { WorkspaceApp } from "../src/App.jsx";
import BenchmarkDashboard from "../src/evaluation/components/BenchmarkDashboard.jsx";
import RetrievedContextList from "../src/evaluation/components/RetrievedContextList.jsx";

const { apiMock, initializeSessionMock, streamAnswerMock, getLatestBenchmarkMock, downloadCsvMock } = vi.hoisted(() => ({
  apiMock: vi.fn(),
  initializeSessionMock: vi.fn(),
  streamAnswerMock: vi.fn(),
  getLatestBenchmarkMock: vi.fn(),
  downloadCsvMock: vi.fn(),
}));

vi.mock("../src/client.js", () => ({
  api: apiMock,
  API_URL: "",
  initializeSession: initializeSessionMock,
  jsonBody: (body, method = "POST") => ({ method, body: JSON.stringify(body) }),
  streamAnswer: streamAnswerMock,
}));

vi.mock("../src/evaluation/evaluationApi.js", () => ({
  getLatestBenchmark: getLatestBenchmarkMock,
  downloadBenchmarkCsv: downloadCsvMock,
}));

let threadMessages;
let threadDocs;

function setWorkspaceMocks() {
  initializeSessionMock.mockResolvedValue(undefined);
  streamAnswerMock.mockResolvedValue({ answer: "Updated answer [1].", answer_id: "answer-next", grounding_valid: true, sources: [] });
  apiMock.mockImplementation(async (path, options = {}) => {
    if (path === "/profile") return { models: ["test-model"] };
    if (path === "/threads" && options.method === "POST") return { id: "thread-test", title: "New chat" };
    if (path === "/threads") return [{ id: "thread-test", title: "Test conversation" }];
    if (path === "/threads/thread-test" && options.method === "DELETE") return { deleted: true };
    if (path === "/threads/thread-test") return { id: "thread-test", messages: threadMessages, documents: threadDocs };
    if (path === "/threads/thread-test/documents" && options.method === "POST") return { accepted: true };
    if (path === "/threads/thread-test/documents") return threadDocs;
    if (path.startsWith("/threads/thread-test/documents/") && options.method === "DELETE") {
      const id = path.split("/").at(-1);
      threadDocs = threadDocs.filter(doc => doc.id !== id);
      return { deleted: true };
    }
    if (path === "/threads/thread-test/feedback/answer-1") return { saved: true };
    throw new Error(`Unexpected mocked API call: ${path} ${options.method || "GET"}`);
  });
}

function openWorkspace({ messages = [], documents = [] } = {}) {
  threadMessages = messages;
  threadDocs = documents;
  sessionStorage.setItem("nova-thread-id", "thread-test");
  render(<WorkspaceApp />);
  return screen.findByRole("textbox", { name: "Message ContextIQ" });
}

describe("critical ContextIQ workspace journeys", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    setWorkspaceMocks();
  });

  it("opens the workspace directly without rendering a full-screen wake-up gate", async () => {
    render(<App />);
    expect(await screen.findByRole("textbox", { name: "Message ContextIQ" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Preparing your AI workspace" })).not.toBeInTheDocument();
  });

  it("removes Violet and Crimson themes and migrates an old saved theme", async () => {
    localStorage.setItem("nova-theme", "violet");
    await openWorkspace();
    await waitFor(() => expect(document.documentElement.dataset.theme).toBe("ember"));
    fireEvent.click(screen.getByRole("button", { name: "Choose theme" }));
    expect(screen.getByRole("radio", { name: /Ember Night/ })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Charcoal & Gold/ })).toBeInTheDocument();
    expect(screen.queryByText("Violet")).not.toBeInTheDocument();
    expect(screen.queryByText("Crimson & Gold")).not.toBeInTheDocument();
    expect(localStorage.getItem("nova-theme")).toBe("ember");
  });

  it("shows the uploaded PDF processing status while keeping the composer available", async () => {
    threadDocs = [{ id: "doc-queued", filename: "guide.pdf", status: "queued", pages: 0, chunks: 0 }];
    apiMock.mockImplementation(async (path, options = {}) => {
      if (path === "/profile") return { models: ["test-model"] };
      if (path === "/threads" && options.method === "POST") return { id: "thread-test", title: "New chat" };
      if (path === "/threads") return [{ id: "thread-test", title: "New chat" }];
      if (path === "/threads/thread-test/documents" && options.method === "POST") return { accepted: true };
      if (path === "/threads/thread-test/documents") return threadDocs;
      throw new Error(`Unexpected mocked API call: ${path}`);
    });
    render(<WorkspaceApp />);
    await screen.findByRole("textbox", { name: "Message ContextIQ" });
    const file = new File(["pdf fixture"], "guide.pdf", { type: "application/pdf" });
    fireEvent.change(screen.getByLabelText("Attach documents"), { target: { files: [file] } });
    expect(await screen.findByText(/Queued/, { selector: ".processing-head span" })).toBeInTheDocument();
    const composer = screen.getByRole("textbox", { name: "Message ContextIQ" });
    expect(composer).toBeEnabled();
    fireEvent.change(composer, { target: { value: "What is in this PDF?" } });
    expect(screen.getByRole("button", { name: "Send message" })).toBeEnabled();
  });

  it("queues an immediate PDF question with its exact ID and executes once after indexing", async () => {
    let resolveUpload;
    let documentFetches = 0;
    apiMock.mockImplementation(async (path, options = {}) => {
      if (path === "/profile") return { models: ["test-model"] };
      if (path === "/threads") return [{ id: "thread-test", title: "Test conversation" }];
      if (path === "/threads/thread-test") return { id: "thread-test", messages: [], documents: [] };
      if (path === "/threads/thread-test/documents" && options.method === "POST") {
        return new Promise(resolve => { resolveUpload = resolve; });
      }
      if (path === "/threads/thread-test/documents") {
        documentFetches += 1;
        return documentFetches === 1
          ? [{ id: "pdf-doc-exact", filename: "facts.pdf", status: "indexing", pages: 0, chunks: 0 }]
          : [{ id: "pdf-doc-exact", filename: "facts.pdf", status: "ready", pages: 1, chunks: 1 }];
      }
      throw new Error(`Unexpected mocked API call: ${path} ${options.method || "GET"}`);
    });
    await openWorkspace();
    fireEvent.change(screen.getByLabelText("Attach documents"), { target: {
      files: [new File(["pdf fixture"], "facts.pdf", { type: "application/pdf" })],
    } });
    await waitFor(() => expect(resolveUpload).toBeTypeOf("function"));
    const composer = screen.getByRole("textbox", { name: "Message ContextIQ" });
    fireEvent.change(composer, { target: { value: "Explain this." } });
    fireEvent.keyDown(composer, { key: "Enter", shiftKey: false });
    expect(screen.getByText(/Waiting for document indexing\.\.\./)).toBeInTheDocument();
    expect(streamAnswerMock).not.toHaveBeenCalled();

    await act(async () => resolveUpload({ id: "pdf-doc-exact", status: "queued" }));
    expect(await screen.findByText(/Indexing/, { selector: ".processing-head span" })).toBeInTheDocument();
    expect(streamAnswerMock).not.toHaveBeenCalled();
    await waitFor(() => expect(streamAnswerMock).toHaveBeenCalledTimes(1), { timeout: 4000 });
    expect(streamAnswerMock.mock.calls[0][1].document_ids).toEqual(["pdf-doc-exact"]);
    expect(screen.getAllByText("Explain this.")).toHaveLength(1);
  });

  it("cancels a queued image question and preserves its draft without running the model", async () => {
    let resolveUpload;
    apiMock.mockImplementation(async (path, options = {}) => {
      if (path === "/profile") return { models: ["test-model"] };
      if (path === "/threads") return [{ id: "thread-test", title: "Test conversation" }];
      if (path === "/threads/thread-test") return { id: "thread-test", messages: [], documents: [] };
      if (path === "/threads/thread-test/documents" && options.method === "POST") {
        return new Promise(resolve => { resolveUpload = resolve; });
      }
      if (path === "/threads/thread-test/documents") return [];
      throw new Error(`Unexpected mocked API call: ${path} ${options.method || "GET"}`);
    });
    await openWorkspace();
    fireEvent.change(screen.getByLabelText("Attach documents"), { target: {
      files: [new File(["image fixture"], "scan.png", { type: "image/png" })],
    } });
    await waitFor(() => expect(resolveUpload).toBeTypeOf("function"));
    const composer = screen.getByRole("textbox", { name: "Message ContextIQ" });
    fireEvent.change(composer, { target: { value: "What does this image say?" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    expect(screen.getByText(/Waiting for document indexing\.\.\./)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(composer).toHaveValue("What does this image say?");
    await act(async () => resolveUpload({ id: "image-doc", status: "queued" }));
    expect(streamAnswerMock).not.toHaveBeenCalled();
  });

  it("retries a failed document query with the same submission and selected document IDs", async () => {
    const ready = { id: "retry-doc", filename: "facts.pdf", status: "ready", pages: 1, chunks: 2 };
    await openWorkspace({ documents: [ready] });
    streamAnswerMock.mockRejectedValueOnce(new Error("The model provider is busy. Please try again shortly."));
    fireEvent.change(screen.getByRole("textbox", { name: "Message ContextIQ" }), {
      target: { value: "Explain this document." },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    expect(await screen.findByText(/model provider is busy/)).toBeInTheDocument();
    expect(document.querySelectorAll(".message-row.user")).toHaveLength(1);
    const firstRequest = streamAnswerMock.mock.calls[0][1];
    expect(firstRequest.document_ids).toEqual(["retry-doc"]);
    expect(firstRequest.submission_id).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await screen.findByText("Updated answer [1].");
    expect(streamAnswerMock).toHaveBeenCalledTimes(2);
    expect(streamAnswerMock.mock.calls[1][1].document_ids).toEqual(["retry-doc"]);
    expect(streamAnswerMock.mock.calls[1][1].submission_id).toBe(firstRequest.submission_id);
    expect(document.querySelectorAll(".message-row.user")).toHaveLength(1);
  });

  it("keeps a failed document question queued through retry and runs it after recovery", async () => {
    let resolveUpload;
    let retried = false;
    apiMock.mockImplementation(async (path, options = {}) => {
      if (path === "/profile") return { models: ["test-model"] };
      if (path === "/threads") return [{ id: "thread-test", title: "Test conversation" }];
      if (path === "/threads/thread-test") return { id: "thread-test", messages: [], documents: [] };
      if (path === "/threads/thread-test/documents" && options.method === "POST") {
        return new Promise(resolve => { resolveUpload = resolve; });
      }
      if (path === "/threads/thread-test/documents/doc-failed/retry") { retried = true; return { status: "queued" }; }
      if (path === "/threads/thread-test/documents") return [retried
        ? { id: "doc-failed", filename: "facts.pdf", status: "ready", pages: 1, chunks: 1 }
        : { id: "doc-failed", filename: "facts.pdf", status: "failed", error: "Worker failed", pages: 0, chunks: 0 }];
      throw new Error(`Unexpected mocked API call: ${path} ${options.method || "GET"}`);
    });
    await openWorkspace();
    fireEvent.change(screen.getByLabelText("Attach documents"), { target: {
      files: [new File(["pdf fixture"], "facts.pdf", { type: "application/pdf" })],
    } });
    await waitFor(() => expect(resolveUpload).toBeTypeOf("function"));
    const composer = screen.getByRole("textbox", { name: "Message ContextIQ" });
    fireEvent.change(composer, { target: { value: "Explain this." } });
    fireEvent.keyDown(composer, { key: "Enter", shiftKey: false });
    await act(async () => resolveUpload({ id: "doc-failed", status: "queued" }));
    expect(await screen.findByText(/failed to index/)).toBeInTheDocument();
    expect(streamAnswerMock).not.toHaveBeenCalled();
    fireEvent.click(within(document.querySelector(".processing-card")).getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(streamAnswerMock).toHaveBeenCalledTimes(1));
    expect(streamAnswerMock.mock.calls[0][1].document_ids).toEqual(["doc-failed"]);
  });

  it("sends an empty scope when the user intentionally deselects the ready document", async () => {
    const ready = { id: "doc-selected-off", filename: "facts.pdf", status: "ready", pages: 1, chunks: 1 };
    await openWorkspace({ documents: [ready] });
    fireEvent.click(screen.getByRole("checkbox", { name: "Use facts.pdf for retrieval" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Message ContextIQ" }), {
      target: { value: "What is a vector database?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expect(streamAnswerMock).toHaveBeenCalledTimes(1));
    expect(streamAnswerMock.mock.calls[0][1].document_ids).toEqual([]);
  });

  it("shows separate PDF/image limits and rejects an oversized PDF before upload", async () => {
    await openWorkspace();
    expect(screen.getByText("PDF up to 100 MB | Images up to 10 MB")).toBeInTheDocument();
    const file = new File(["small fixture"], "large.pdf", { type: "application/pdf" });
    Object.defineProperty(file, "size", { configurable: true, value: 100 * 1024 * 1024 + 1 });
    fireEvent.change(screen.getByLabelText("Attach documents"), { target: { files: [file] } });
    expect((await screen.findAllByText("PDF files must be 100 MiB or smaller.")).length).toBeGreaterThan(0);
    expect(apiMock.mock.calls.some(([path, options]) => path === "/threads/thread-test/documents" && options?.method === "POST")).toBe(false);
  });

  it("clears a completed PDF card from the composer after sending its question", async () => {
    await openWorkspace();
    apiMock.mockImplementation(async (path, options = {}) => {
      if (path === "/threads/thread-test/documents" && options.method === "POST") {
        threadDocs = [{ id: "doc-ready", filename: "guide.pdf", status: "ready", pages: 2, chunks: 4, size_bytes: 1024 }];
        return { id: "doc-ready" };
      }
      if (path === "/threads/thread-test/documents") return threadDocs;
      if (path === "/threads") return [{ id: "thread-test", title: "Test conversation" }];
      throw new Error(`Unexpected mocked API call: ${path} ${options.method || "GET"}`);
    });
    fireEvent.change(screen.getByLabelText("Attach documents"), {
      target: { files: [new File(["pdf fixture"], "guide.pdf", { type: "application/pdf" })] },
    });
    await waitFor(() => expect(screen.getByText(/Ready/, { selector: ".processing-head span" })).toBeInTheDocument());
    fireEvent.change(screen.getByRole("textbox", { name: "Message ContextIQ" }), {
      target: { value: "Summarize this PDF." },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await screen.findByText("Updated answer [1].");
    expect(document.querySelector(".processing-card")).not.toBeInTheDocument();
    fireEvent.click(document.querySelector(".chat-documents-menu > summary"));
    expect(screen.getByText("guide.pdf")).toBeInTheDocument();
  });

  it("copies an assistant response using the clipboard", async () => {
    await openWorkspace({ messages: [{ role: "assistant", content: "A grounded answer.", answer_id: "answer-1", sources: [], grounding_valid: true }] });
    expect(document.querySelector(".assistant-message-logo")).toBeInTheDocument();
    expect(screen.getByLabelText("Answer sources")).toHaveTextContent("No document sources used for this response.");
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    fireEvent.click(screen.getByRole("button", { name: "Copy answer" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith("A grounded answer."));
  });

  it("shows each answer's actual source filename, page, and excerpt", async () => {
    await openWorkspace({ messages: [{
      role: "assistant", content: "The image lists these topics [1].", answer_id: "answer-source",
      grounding_valid: true,
      sources: [{ content: "OOPS, Operating System, DBMS + SQL", metadata: {
        citation_id: 1, document_id: "doc-image", source_filename: "Screenshot.png", page_number: 1,
        chunk_id: "chunk-image",
      } }],
    }] });
    expect(screen.getByRole("link", { name: "Open source 1" })).toBeInTheDocument();
    expect(screen.getByText("Screenshot.png · Page 1")).toBeInTheDocument();
    expect(screen.getByText("OOPS, Operating System, DBMS + SQL")).toBeInTheDocument();
  });

  it("regenerates the latest response without duplicating its user message", async () => {
    await openWorkspace({ messages: [
      { role: "user", content: "Explain the document." },
      { role: "assistant", content: "Previous answer.", answer_id: "answer-1", sources: [], grounding_valid: true },
    ] });
    fireEvent.click(screen.getByRole("button", { name: "Regenerate answer" }));
    await screen.findByText("Updated answer [1].");
    expect(document.querySelectorAll(".message-row.user")).toHaveLength(1);
    expect(streamAnswerMock.mock.calls[0][1]).toMatchObject({ message: "Explain the document.", regenerate: true });
  });

  it("stops a streamed response and restores the unsent question", async () => {
    await openWorkspace();
    streamAnswerMock.mockImplementation((_path, _data, _event, signal) => new Promise((_resolve, reject) => {
      signal.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), { once: true });
    }));
    const input = screen.getByRole("textbox", { name: "Message ContextIQ" });
    fireEvent.change(input, { target: { value: "Please explain this." } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expect(document.querySelector(".assistant-message-logo")).toBeInTheDocument());
    fireEvent.click(await screen.findByRole("button", { name: "Stop response" }));
    await waitFor(() => expect(input).toHaveValue("Please explain this."));
    expect(document.querySelectorAll(".message-row.user")).toHaveLength(0);
  });

  it("limits retrieval to selected documents and deletes a document from this conversation", async () => {
    await openWorkspace({ documents: [
      { id: "doc-a", filename: "alpha.pdf", status: "ready", pages: 2, chunks: 3 },
      { id: "doc-b", filename: "beta.pdf", status: "ready", pages: 3, chunks: 4 },
    ] });
    fireEvent.click(document.querySelector(".chat-documents-menu > summary"));
    const first = screen.getByRole("checkbox", { name: "Use alpha.pdf for retrieval" });
    fireEvent.click(first);
    fireEvent.click(screen.getByRole("button", { name: "Delete alpha.pdf" }));
    await waitFor(() => expect(apiMock).toHaveBeenCalledWith("/threads/thread-test/documents/doc-a", expect.objectContaining({ method: "DELETE" })));
    const input = screen.getByRole("textbox", { name: "Message ContextIQ" });
    fireEvent.change(input, { target: { value: "According to the uploaded reports, what changed?" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => expect(streamAnswerMock).toHaveBeenCalled());
    expect(streamAnswerMock.mock.calls[0][1].document_ids).toEqual(["doc-b"]);
  });

  it("lets the document cross cancel and remove an indexing document", async () => {
    await openWorkspace({ documents: [
      { id: "doc-busy", filename: "busy.pdf", status: "indexing", pages: 1, chunks: 0 },
    ] });
    // The API acknowledges cancellation before the indexing worker removes the row.
    apiMock.mockImplementation(async (path, options = {}) => {
      if (path === "/threads/thread-test/documents/doc-busy" && options.method === "DELETE") {
        return { deleted: false, status: "cancelling" };
      }
      throw new Error(`Unexpected mocked API call: ${path} ${options.method || "GET"}`);
    });
    fireEvent.click(document.querySelector(".chat-documents-menu > summary"));
    const remove = screen.getByRole("button", { name: "Delete busy.pdf" });
    expect(remove).toBeEnabled();
    fireEvent.click(remove);
    await waitFor(() => expect(apiMock).toHaveBeenCalledWith(
      "/threads/thread-test/documents/doc-busy", expect.objectContaining({ method: "DELETE" })
    ));
    await waitFor(() => expect(screen.queryByText("busy.pdf")).not.toBeInTheDocument());
  });

  it("offers a re-upload action when a failed document has no retained original", async () => {
    const missing = { id: "doc-missing", filename: "scan.png", status: "failed", error: "Original unavailable", original_available: false };
    threadDocs = [missing];
    apiMock.mockImplementation(async (path, options = {}) => {
      if (path === "/profile") return { models: ["test-model"] };
      if (path === "/threads" && options.method === "POST") return { id: "thread-test", title: "New chat" };
      if (path === "/threads") return [{ id: "thread-test", title: "Test conversation" }];
      if (path === "/threads/thread-test") return { id: "thread-test", messages: [], documents: threadDocs };
      if (path === "/threads/thread-test/documents") return threadDocs;
      if (path === "/threads/thread-test/documents/doc-missing/reupload") {
        threadDocs = [{ ...missing, filename: "scan.png", status: "queued", original_available: true }];
        return { id: "doc-missing", filename: "scan.png", status: "queued" };
      }
      throw new Error(`Unexpected mocked API call: ${path} ${options.method || "GET"}`);
    });
    await openWorkspace({ documents: [missing] });
    fireEvent.click(await screen.findByRole("button", { name: "Re-upload" }));
    const image = new File(["image"], "scan.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Attach documents"), { target: { files: [image] } });
    await waitFor(() => expect(apiMock).toHaveBeenCalledWith(
      "/threads/thread-test/documents/doc-missing/reupload", expect.objectContaining({ method: "POST", body: expect.any(FormData) })
    ));
    expect(screen.getByRole("button", { name: "Send message" })).toBeInTheDocument();
  });
});

describe("evaluation dashboard controls", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    getLatestBenchmarkMock.mockResolvedValue({
      run_id: "run-12345678",
      created_at: "2026-12-21T00:00:00Z",
      dataset_version: "v1",
      summary: {
        dense: { recall_at_5: 0.5, mrr_at_5: 0.4, judge_metrics: {} },
        hybrid_rrf: { recall_at_5: 0.8, mrr_at_5: 0.7, judge_metrics: {} },
      },
      queries: [
        { pipeline: "dense", case_id: "dense-case", question: "dense question", contexts: [] },
        { pipeline: "hybrid_rrf", case_id: "hybrid-case", question: "hybrid question", contexts: [] },
      ],
    });
    downloadCsvMock.mockResolvedValue(new Blob(["pipeline,case_id\ndense,dense-case"], { type: "text/csv" }));
  });

  it("filters configurations and exposes JSON and CSV exports for the selected report", async () => {
    const created = [];
    URL.createObjectURL = vi.fn(blob => { created.push(blob); return "blob:test"; });
    URL.revokeObjectURL = vi.fn();
    HTMLAnchorElement.prototype.click = vi.fn();
    render(<BenchmarkDashboard />);
    await screen.findByText("dense-case", { exact: false }).catch(() => {});
    const filter = await screen.findByLabelText("Filter benchmark configuration");
    fireEvent.change(filter, { target: { value: "hybrid_rrf" } });
    expect(screen.getByRole("row", { name: /Hybrid \+ RRF/ })).toBeInTheDocument();
    expect(screen.queryByRole("row", { name: /Dense baseline/ })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Export benchmark JSON" }));
    await waitFor(async () => expect(JSON.parse(await created.at(-1).text()).queries).toHaveLength(1));
    expect(JSON.parse(await created.at(-1).text()).queries[0].pipeline).toBe("hybrid_rrf");
    fireEvent.click(screen.getByRole("button", { name: "Export benchmark CSV" }));
    await waitFor(async () => expect(await created.at(-1).text()).toContain("hybrid-case"));
  });
});

describe("answer retrieval evidence display", () => {
  it("distinguishes general answers from completed retrieval with no results", () => {
    const { rerender } = render(<RetrievedContextList contexts={[]} retrievalStatus="not_performed" />);
    expect(screen.getByText("No document retrieval performed for this answer.")).toBeInTheDocument();
    rerender(<RetrievedContextList contexts={[]} retrievalStatus="no_results" />);
    expect(screen.getByText("Document retrieval completed but found no matching chunks.")).toBeInTheDocument();
    rerender(<RetrievedContextList contexts={[]} retrievalStatus="failed" />);
    expect(screen.getByText("Document retrieval failed. No retrieved chunks are available.")).toBeInTheDocument();
  });

  it("renders the saved chunk count, source page, and retrieval stage counts", () => {
    render(<RetrievedContextList retrievalStatus="retrieved"
      retrievalCounts={{ dense: 4, sparse: 3, rrf: 5, reranked: 2, context_accepted: 2 }}
      retrievedChunkCount={1}
      contexts={[{ content: "The source says revenue increased.", metadata: {
        source_file: "annual-report.pdf", page_number: 7, score: 0.82,
      } }]} />);
    expect(screen.getByText("1 chunk")).toBeInTheDocument();
    expect(screen.getByText("Dense 4 · Sparse 3 · RRF 5 · Reranked 2 · Evidence 2")).toBeInTheDocument();
    expect(screen.getByText("annual-report.pdf")).toBeInTheDocument();
    expect(screen.getByText("Page: 7")).toBeInTheDocument();
    expect(screen.getByText("The source says revenue increased.")).toBeInTheDocument();
  });
});
