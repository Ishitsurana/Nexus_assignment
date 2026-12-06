import React, { useEffect, useMemo, useState } from "https://esm.sh/react@18.3.1";
import { createRoot } from "https://esm.sh/react-dom@18.3.1/client";
import htm from "https://esm.sh/htm@3.1.1";

const html = htm.bind(React.createElement);

const MODES = [
  { id: "vector", label: "Vector (FAISS)" },
  { id: "hybrid", label: "Hybrid (FAISS + BM25)" },
  { id: "hybrid_rerank", label: "Hybrid + Rerank" },
];

const STRENGTH_STYLES = {
  strong: "bg-emerald-50 text-emerald-800 border-emerald-200",
  moderate: "bg-amber-50 text-amber-800 border-amber-200",
  weak: "bg-rose-50 text-rose-800 border-rose-200",
};

function ScoreBar({ label, value }) {
  if (value === null || value === undefined) return null;
  const pct = Math.max(0, Math.min(100, Math.round(value * 100)));
  return html`
    <div className="flex items-center gap-2 text-[11px] font-mono text-muted">
      <span className="w-12 shrink-0">${label}</span>
      <div className="flex-1 h-1.5 bg-[#EDE9E0] rounded-full overflow-hidden">
        <div
          className="h-full bg-ink/75 rounded-full transition-all duration-300"
          style=${{ width: `${pct}%` }}
        />
      </div>
      <span className="w-10 text-right">${value.toFixed(2)}</span>
    </div>
  `;
}

function CitedAnswer({ text, onSelectDoc }) {
  const parts = useMemo(() => text.split(/(\[doc\d+\])/g), [text]);
  return html`
    <div className="text-[15px] leading-relaxed text-ink whitespace-pre-wrap">
      ${parts.map((part, idx) => {
        const match = part.match(/^\[(doc\d+)\]$/);
        if (match) {
          const docId = match[1];
          return html`
            <button
              key=${idx}
              type="button"
              onClick=${() => onSelectDoc(docId)}
              className="inline-flex items-center px-1.5 py-0.5 mx-0.5 rounded border border-accent/30 bg-accentSoft text-accent font-mono text-[11px] font-medium hover:bg-accent hover:text-white transition-colors align-baseline"
              title=${`Inspect ${docId}`}
            >
              ${docId}
            </button>
          `;
        }
        return html`<span key=${idx}>${part}</span>`;
      })}
    </div>
  `;
}

function App() {
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);
  const [allDocs, setAllDocs] = useState([]);
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("hybrid_rerank");
  const [topK, setTopK] = useState(5);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [activeDocId, setActiveDocId] = useState(null);
  const [drawerDoc, setDrawerDoc] = useState(null);
  const [showCorpus, setShowCorpus] = useState(false);

  useEffect(() => {
    fetch("/api/health").then((r) => r.json()).then(setHealth).catch(() => {});
    fetch("/api/samples").then((r) => r.json()).then(setSamples).catch(() => {});
    fetch("/api/documents").then((r) => r.json()).then(setAllDocs).catch(() => {});
  }, []);

  async function runQuery(customQuery) {
    const q = (customQuery ?? query).trim();
    if (!q || loading) return;
    if (customQuery !== undefined) setQuery(customQuery);
    setLoading(true);
    setError("");
    setActiveDocId(null);

    try {
      const res = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, mode, top_k: topK }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Request failed (${res.status})`);
      }
      const data = await res.json();
      setResult(data);
    } catch (e) {
      setError(e.message || "Failed to query RAG pipeline.");
    } finally {
      setLoading(false);
    }
  }

  async function openDocument(docId) {
    setActiveDocId(docId);
    try {
      const res = await fetch(`/api/documents/${docId}`);
      if (res.ok) {
        setDrawerDoc(await res.json());
      }
    } catch (_) {}
  }

  return html`
    <div className="min-h-screen flex flex-col">
      <!-- Top Editorial Header -->
      <header className="sticky top-0 z-20 bg-paper/95 backdrop-blur border-b border-border">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <span className="inline-flex items-center justify-center w-7 h-7 rounded bg-ink text-paper font-mono text-xs font-medium">
              PP
            </span>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="font-serif text-xl tracking-tight leading-none">
                  Panama Papers Dossier
                </h1>
                <span className="hidden sm:inline-block text-[11px] font-mono px-2 py-0.5 rounded-full border border-border bg-surface text-muted">
                  ${health ? `${health.documents_count} docs · ${health.chunks_count} chunks` : "Loading corpus..."}
                </span>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <!-- Retrieval Mode Toggle -->
            <div className="hidden md:flex items-center bg-[#EDE9E0] p-0.5 rounded-lg border border-border">
              ${MODES.map(
                (m) => html`
                  <button
                    key=${m.id}
                    type="button"
                    onClick=${() => setMode(m.id)}
                    className=${`px-2.5 py-1 rounded-md text-xs font-medium transition-all ${
                      mode === m.id
                        ? "bg-surface text-ink shadow-sm"
                        : "text-muted hover:text-ink"
                    }`}
                  >
                    ${m.label}
                  </button>
                `
              )}
            </div>

            <!-- Top-K Selector -->
            <select
              value=${topK}
              onChange=${(e) => setTopK(Number(e.target.value))}
              className="h-8 px-2 rounded-lg border border-border bg-surface text-xs font-mono text-ink"
              title="Top-K chunks"
            >
              <option value=${3}>top-3</option>
              <option value=${5}>top-5</option>
              <option value=${8}>top-8</option>
            </select>

            <button
              type="button"
              onClick=${() => setShowCorpus(true)}
              className="h-8 px-3 rounded-lg border border-border bg-surface text-xs font-medium text-ink hover:bg-[#EDE9E0] transition-colors"
            >
              Corpus (${allDocs.length})
            </button>
          </div>
        </div>
      </header>

      <!-- Main Split Workspace -->
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
        <!-- Left Pane: Query + Grounded Brief -->
        <section className="lg:col-span-7 flex flex-col gap-5">
          <!-- Prompt Input Card -->
          <div className="bg-surface border border-border rounded-xl p-4 shadow-[0_1px_2px_rgba(0,0,0,0.03)]">
            <form
              onSubmit=${(e) => {
                e.preventDefault();
                runQuery();
              }}
              className="flex flex-col gap-3"
            >
              <textarea
                rows=${2}
                value=${query}
                onChange=${(e) => setQuery(e.target.value)}
                onKeyDown=${(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    runQuery();
                  }
                }}
                placeholder="Ask an investigative question across the 25 Panama Papers documents..."
                className="w-full resize-none bg-transparent text-[15px] text-ink placeholder:text-muted/70 focus:outline-none"
              />
              <div className="flex items-center justify-between pt-2 border-t border-border/70">
                <div className="flex items-center gap-2 text-[11px] font-mono text-muted">
                  <span>LLM: ${health?.llm_model || "groq"}</span>
                  <span>·</span>
                  <span>Mode: ${mode}</span>
                </div>
                <button
                  type="submit"
                  disabled=${loading || !query.trim()}
                  className="px-4 py-1.5 rounded-lg bg-ink text-paper text-xs font-medium hover:bg-ink/90 disabled:opacity-40 transition-all"
                >
                  ${loading ? "Retrieving & Verifying..." : "Investigate"}
                </button>
              </div>
            </form>
          </div>

          <!-- Sample Benchmark Pills -->
          ${samples.length > 0 &&
          html`
            <div className="flex flex-wrap gap-1.5">
              ${samples.map(
                (s) => html`
                  <button
                    key=${s.question_id}
                    type="button"
                    onClick=${() => runQuery(s.question)}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border border-border bg-surface/80 hover:bg-surface hover:border-ink/30 text-xs text-ink transition-colors text-left"
                  >
                    <span className="font-mono text-[10px] text-muted uppercase">
                      ${s.question_type}
                    </span>
                    <span className="truncate max-w-[260px]">${s.question}</span>
                  </button>
                `
              )}
            </div>
          `}

          ${error &&
          html`
            <div className="p-4 rounded-xl border border-rose-200 bg-rose-50 text-rose-900 text-sm">
              ${error}
            </div>
          `}

          <!-- Grounded Answer Brief -->
          ${result
            ? html`
                <article className="bg-surface border border-border rounded-xl p-6 shadow-[0_1px_2px_rgba(0,0,0,0.03)] flex flex-col gap-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-border">
                    <div className="flex items-center gap-2">
                      ${result.abstained
                        ? html`
                            <span className="px-2.5 py-0.5 rounded-full text-[11px] font-mono font-medium bg-accentSoft text-accent border border-accent/30">
                              INSUFFICIENT EVIDENCE · ABSTAINED
                            </span>
                          `
                        : html`
                            <span className="px-2.5 py-0.5 rounded-full text-[11px] font-mono font-medium bg-[#EDE9E0] text-ink">
                              EVIDENCE-GROUNDED BRIEF
                            </span>
                          `}
                      <span
                        className=${`px-2 py-0.5 rounded-full text-[11px] font-mono border ${
                          STRENGTH_STYLES[result.evidence_strength] || STRENGTH_STYLES.moderate
                        }`}
                      >
                        ${result.evidence_strength.toUpperCase()} (${result.top_score.toFixed(2)})
                      </span>
                    </div>
                    <span className="font-mono text-[11px] text-muted">
                      ${result.citations.length} cited source${result.citations.length === 1 ? "" : "s"}
                    </span>
                  </div>

                  <${CitedAnswer} text=${result.answer} onSelectDoc=${openDocument} />

                  ${result.unverified_citations?.length > 0 &&
                  html`
                    <div className="text-xs font-mono text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
                      Warning: Unverified citation(s) not in retrieved context: ${result.unverified_citations.join(", ")}
                    </div>
                  `}

                  ${result.citations.length > 0 &&
                  html`
                    <div className="pt-4 border-t border-border flex flex-col gap-2">
                      <h3 className="text-[11px] font-mono uppercase tracking-wider text-muted">
                        Verified Source References
                      </h3>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                        ${result.citations.map(
                          (c) => html`
                            <div
                              key=${c.document_id}
                              className="p-2.5 rounded-lg border border-border bg-paper/60 flex flex-col gap-1"
                            >
                              <div className="flex items-center justify-between gap-2">
                                <button
                                  type="button"
                                  onClick=${() => openDocument(c.document_id)}
                                  className="font-mono text-xs font-medium text-accent hover:underline"
                                >
                                  ${c.document_id}
                                </button>
                                <span className="font-mono text-[10px] text-muted">
                                  ${c.reference_date}
                                </span>
                              </div>
                              <div className="text-xs font-medium text-ink line-clamp-1">
                                ${c.title}
                              </div>
                              ${c.source_urls?.[0] &&
                              html`
                                <a
                                  href=${c.source_urls[0]}
                                  target="_blank"
                                  rel="noreferrer"
                                  className="text-[11px] text-muted hover:text-ink underline truncate"
                                >
                                  ICIJ Source ↗
                                </a>
                              `}
                            </div>
                          `
                        )}
                      </div>
                    </div>
                  `}
                </article>
              `
            : html`
                <div className="bg-surface/60 border border-dashed border-border rounded-xl p-10 text-center flex flex-col items-center gap-2">
                  <p className="font-serif text-2xl text-ink">
                    Interrogate the Panama Papers Corpus
                  </p>
                  <p className="text-sm text-muted max-w-md">
                    Select a benchmark question above or type your own query. Every answer is grounded strictly in retrieved passages with verifiable citations—or explicitly abstains when evidence is missing.
                  </p>
                </div>
              `}
        </section>

        <!-- Right Pane: Evidence Inspector -->
        <aside className="lg:col-span-5 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-mono uppercase tracking-wider text-muted">
              Retrieved Evidence Inspector
            </h2>
            ${result &&
            html`
              <span className="text-[11px] font-mono text-muted">
                Top ${result.retrieved_chunks.length} passages
              </span>
            `}
          </div>

          ${result
            ? html`
                <div className="flex flex-col gap-3">
                  ${result.retrieved_chunks.map((chunk) => {
                    const isHighlighted = activeDocId === chunk.document_id;
                    return html`
                      <div
                        key=${chunk.chunk_id}
                        className=${`bg-surface rounded-xl p-4 border transition-all flex flex-col gap-2.5 ${
                          isHighlighted
                            ? "border-accent ring-1 ring-accent/30"
                            : "border-border"
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div>
                            <div className="flex items-center gap-2">
                              <span className="font-mono text-[11px] px-1.5 py-0.5 rounded bg-[#EDE9E0] text-ink font-medium">
                                #${chunk.rank}
                              </span>
                              <button
                                type="button"
                                onClick=${() => openDocument(chunk.document_id)}
                                className="font-mono text-xs font-medium text-accent hover:underline"
                              >
                                ${chunk.document_id}
                              </button>
                              <span className="font-mono text-[10px] text-muted">
                                ${chunk.chunk_id} · ${chunk.reference_date}
                              </span>
                            </div>
                            <div className="text-xs font-medium text-ink mt-1">
                              ${chunk.title}
                            </div>
                          </div>
                          <button
                            type="button"
                            onClick=${() => openDocument(chunk.document_id)}
                            className="shrink-0 text-[11px] font-mono text-muted hover:text-ink border border-border rounded px-2 py-0.5"
                          >
                            Read Doc
                          </button>
                        </div>

                        <p className="text-xs leading-relaxed text-ink/90 bg-paper/70 p-2.5 rounded-lg border border-border/60">
                          ${chunk.text}
                        </p>

                        <div className="flex flex-col gap-1 pt-1">
                          <${ScoreBar} label="Vector" value=${chunk.vector_score} />
                          <${ScoreBar} label="BM25" value=${chunk.bm25_score} />
                          <${ScoreBar} label="Rerank" value=${chunk.rerank_score} />
                        </div>
                      </div>
                    `;
                  })}
                </div>
              `
            : html`
                <div className="bg-surface/40 border border-border rounded-xl p-6 text-xs text-muted font-mono">
                  No passages retrieved yet. Submit a query to inspect ranked chunks, vector cosine scores, BM25 keyword scores, and cross-encoder rerank confidence.
                </div>
              `}
        </aside>
      </main>

      <!-- Document Reader Slide-Over Modal -->
      ${drawerDoc &&
      html`
        <div
          className="fixed inset-0 z-40 bg-ink/35 backdrop-blur-[1px] flex justify-end"
          onClick=${() => setDrawerDoc(null)}
        >
          <div
            className="w-full max-w-xl bg-surface h-full shadow-2xl border-l border-border p-6 overflow-y-auto scrollbar-thin flex flex-col gap-4"
            onClick=${(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-4 pb-3 border-b border-border">
              <div>
                <div className="flex items-center gap-2 font-mono text-xs text-muted">
                  <span className="text-accent font-medium">${drawerDoc.document_id}</span>
                  <span>·</span>
                  <span>${drawerDoc.document_type}</span>
                  <span>·</span>
                  <span>${drawerDoc.reference_date}</span>
                </div>
                <h2 className="font-serif text-2xl text-ink mt-1">${drawerDoc.title}</h2>
              </div>
              <button
                type="button"
                onClick=${() => setDrawerDoc(null)}
                className="px-2.5 py-1 rounded border border-border text-xs font-mono hover:bg-paper"
              >
                Close
              </button>
            </div>

            <div className="text-sm leading-relaxed text-ink whitespace-pre-wrap">
              ${drawerDoc.body_text}
            </div>

            ${drawerDoc.source_label &&
            html`
              <div className="text-xs text-muted border-t border-border pt-3">
                <span className="font-mono uppercase text-[10px] block mb-1">Attribution</span>
                ${drawerDoc.source_label}
              </div>
            `}

            ${drawerDoc.source_urls?.length > 0 &&
            html`
              <div className="flex flex-col gap-1 border-t border-border pt-3">
                <span className="font-mono uppercase text-[10px] text-muted">Source URLs</span>
                ${drawerDoc.source_urls.map(
                  (url) => html`
                    <a
                      key=${url}
                      href=${url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-xs text-accent hover:underline break-all"
                    >
                      ${url}
                    </a>
                  `
                )}
              </div>
            `}
          </div>
        </div>
      `}

      <!-- Corpus Browser Modal -->
      ${showCorpus &&
      html`
        <div
          className="fixed inset-0 z-40 bg-ink/35 backdrop-blur-[1px] flex items-center justify-center p-4"
          onClick=${() => setShowCorpus(false)}
        >
          <div
            className="w-full max-w-3xl max-h-[80vh] bg-surface rounded-xl border border-border shadow-2xl flex flex-col overflow-hidden"
            onClick=${(e) => e.stopPropagation()}
          >
            <div className="px-5 py-4 border-b border-border flex items-center justify-between">
              <h2 className="font-serif text-xl">Corpus Index (${allDocs.length} Documents)</h2>
              <button
                type="button"
                onClick=${() => setShowCorpus(false)}
                className="px-2.5 py-1 rounded border border-border text-xs font-mono hover:bg-paper"
              >
                Close
              </button>
            </div>
            <div className="p-4 overflow-y-auto scrollbar-thin divide-y divide-border/70">
              ${allDocs.map(
                (d) => html`
                  <div key=${d.document_id} className="py-2.5 flex items-center justify-between gap-4">
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-xs text-accent font-medium">${d.document_id}</span>
                        <span className="font-mono text-[10px] text-muted">${d.reference_date}</span>
                        <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-paper border border-border text-muted">
                          ${d.document_type}
                        </span>
                      </div>
                      <div className="text-sm font-medium text-ink">${d.title}</div>
                    </div>
                    <button
                      type="button"
                      onClick=${() => {
                        setShowCorpus(false);
                        openDocument(d.document_id);
                      }}
                      className="shrink-0 px-2.5 py-1 rounded border border-border text-xs font-mono hover:bg-paper"
                    >
                      Open
                    </button>
                  </div>
                `
              )}
            </div>
          </div>
        </div>
      `}
    </div>
  `;
}

createRoot(document.getElementById("root")).render(html`<${App} />`);
