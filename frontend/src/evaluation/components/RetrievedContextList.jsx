function metadataValue(metadata, names) {
  const key = Object.keys(metadata || {}).find((candidate) => names.includes(candidate.toLowerCase()));
  return key ? metadata[key] : null;
}

export default function RetrievedContextList({ contexts = [] }) {
  return (
    <section className="evaluation-section">
      <div className="evaluation-section-heading">
        <h3>Retrieved contexts</h3><span>{contexts.length} chunks</span>
      </div>
      {contexts.length === 0 ? (
        <p className="evaluation-muted">No context chunks were captured for this answer.</p>
      ) : contexts.map((context, index) => {
        const metadata = context.metadata || {};
        const source = metadataValue(metadata, ["source", "filename", "file_name", "document"]);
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
    </section>
  );
}
