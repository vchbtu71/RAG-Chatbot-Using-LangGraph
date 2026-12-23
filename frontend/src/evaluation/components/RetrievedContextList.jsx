function metadataValue(metadata, names) {
  const key = Object.keys(metadata || {}).find((candidate) => names.includes(candidate.toLowerCase()));
  return key ? metadata[key] : null;
}

export default function RetrievedContextList({ contexts = [], retrievalStatus, retrievalCounts = {}, retrievedChunkCount }) {
  const chunkCount = Number.isInteger(retrievedChunkCount) ? retrievedChunkCount : contexts.length;
  const emptyMessage = {
    not_performed: "No document retrieval performed for this answer.",
    failed: "Document retrieval failed. No retrieved chunks are available.",
    no_documents: "No ready selected documents were available for retrieval.",
    no_results: "Document retrieval completed but found no matching chunks.",
    insufficient_evidence: "Chunks were retrieved, but they did not provide enough evidence to answer.",
  }[retrievalStatus] || "No context chunks were captured for this answer.";
  const stageSummary = [
    ["Dense", retrievalCounts.dense], ["Sparse", retrievalCounts.sparse], ["Text fallback", retrievalCounts.text_fallback],
    ["RRF", retrievalCounts.rrf], ["Reranked", retrievalCounts.reranked],
    ["Evidence", retrievalCounts.context_accepted],
  ].filter(([, count]) => Number.isFinite(count));
  return (
    <section className="evaluation-section evaluation-collapsible-section">
      <details className="evaluation-collapsible">
      <summary><span>Retrieved contexts</span><span>{chunkCount} {chunkCount === 1 ? "chunk" : "chunks"}</span></summary>
      {stageSummary.length > 0 && <p className="evaluation-muted" aria-label="Retrieval stage counts">
        {stageSummary.map(([name, count]) => `${name} ${count}`).join(" · ")}
      </p>}
      {contexts.length === 0 ? (
        <p className="evaluation-muted">{emptyMessage}</p>
      ) : contexts.map((context, index) => {
        const metadata = context.metadata || {};
        const source = metadataValue(metadata, ["source", "source_file", "source_filename", "filename", "file_name", "document"]);
        const page = metadataValue(metadata, ["page", "page_number"]);
        const score = metadataValue(metadata, ["score", "relevance_score", "qdrant_score"]);
        return (
          <details className="retrieved-context" key={`${index}-${source || "context"}`} open={index === 0}>
            <summary><span>Context {index + 1}</span><span>{source || (page != null ? `Page ${page}` : "Captured chunk")}</span></summary>
            <div className="retrieved-context-meta">
              {source && <span>Source: {String(source)}</span>}
              {page != null && <span>Page: {String(page)}</span>}
              {score != null && Number.isFinite(Number(score)) && <span>Retrieval score: {Number(score).toFixed(3)}</span>}
            </div>
            <p>{context.content}</p>
          </details>
        );
      })}
      </details>
    </section>
  );
}
