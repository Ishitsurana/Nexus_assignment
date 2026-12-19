import React, { useEffect, useMemo, useState } from "https://esm.sh/react@18.3.1";
import { createRoot } from "https://esm.sh/react-dom@18.3.1/client";
import htm from "https://esm.sh/htm@3.1.1";

const html = htm.bind(React.createElement);

const CATEGORIES = [
  { id: "all", label: "ALL" },
  { id: "inference_query", label: "INFERENCE" },
  { id: "comparison_query", label: "COMPARISON" },
  { id: "temporal_query", label: "TEMPORAL" },
  { id: "null_query", label: "UNANSWERABLE" },
];

const TYPE_BADGES = {
  inference_query: "bg-tealSoft/70 text-tealDeep border-tealDeep/20",
  comparison_query: "bg-amber-50 text-amber-900 border-amber-200",
  temporal_query: "bg-sky-50 text-sky-900 border-sky-200",
  null_query: "bg-coralSoft text-coral border-coral/30",
};

function HeroArtwork() {
  return html`
    <svg viewBox="0 0 420 260" className="w-full h-auto select-none" aria-hidden="true">
      <defs>
        <linearGradient id="sunGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#F3D299" />
          <stop offset="100%" stopColor="#D96B43" />
        </linearGradient>
      </defs>
      <!-- Warm Sun -->
      <circle cx="290" cy="108" r="64" fill="url(#sunGrad)" opacity="0.92" />
      <!-- Layered Geometric Hills / Waves -->
      <path d="M0 190 Q110 135 220 185 T420 175 L420 260 L0 260 Z" fill="#0F4D4E" />
      <path d="M0 212 Q140 175 260 210 T420 202 L420 260 L0 260 Z" fill="#082E30" />
      <!-- Signal Tower / Investigation Beacon -->
      <rect x="315" y="96" width="22" height="92" rx="2" fill="#F5F4EE" />
      <polygon points="311,96 341,96 326,74" fill="#D96B43" />
      <rect x="321" y="114" width="10" height="14" rx="1" fill="#0B3B3C" />
      <line x1="315" y1="138" x2="337" y2="138" stroke="#D96B43" strokeWidth="4" />
      <line x1="315" y1="158" x2="337" y2="158" stroke="#D96B43" strokeWidth="4" />
      <!-- Subtle Search Orbit Rings -->
      <circle cx="326" cy="84" r="22" fill="none" stroke="#F3D299" strokeWidth="1" strokeDasharray="3 4" opacity="0.65" />
      <circle cx="326" cy="84" r="38" fill="none" stroke="#88BDB9" strokeWidth="1" strokeDasharray="2 5" opacity="0.45" />
    </svg>
  `;
}

function CardPattern({ variant = 0 }) {
  const idx = variant % 3;
  if (idx === 0) {
    return html`
      <svg viewBox="0 0 320 90" className="w-full h-20 bg-tealDeep" preserveAspectRatio="xMidYMid slice">
        <circle cx="255" cy="45" r="26" fill="#D96B43" opacity="0.9" />
        <g stroke="#88BDB9" strokeWidth="0.8" fill="none" opacity="0.55">
          <circle cx="80" cy="45" r="55" />
          <circle cx="80" cy="45" r="40" />
          <circle cx="80" cy="45" r="25" />
          <line x1="0" y1="45" x2="320" y2="45" />
        </g>
      </svg>
    `;
  }
  if (idx === 1) {
    return html`
      <svg viewBox="0 0 320 90" className="w-full h-20 bg-[#104647]" preserveAspectRatio="xMidYMid slice">
        <polygon points="160,12 225,45 160,78 95,45" fill="#D96B43" opacity="0.85" />
        <polygon points="160,24 225,57 160,90 95,57" fill="#F5F4EE" opacity="0.22" />
        <line x1="20" y1="45" x2="300" y2="45" stroke="#88BDB9" strokeWidth="0.8" strokeDasharray="4 4" />
      </svg>
    `;
  }
  return html`
    <svg viewBox="0 0 320 90" className="w-full h-20 bg-tealDark" preserveAspectRatio="xMidYMid slice">
      <path d="M0 70 Q80 20 160 65 T320 40" fill="none" stroke="#88BDB9" strokeWidth="1.2" opacity="0.6" />
      <path d="M0 80 Q90 35 180 72 T320 55" fill="none" stroke="#D96B43" strokeWidth="1.2" opacity="0.7" />
      <circle cx="240" cy="36" r="18" fill="#D96B43" opacity="0.88" />
    </svg>
  `;
}

function CitedText({ text, onSelectDoc }) {
  const parts = useMemo(() => text.split(/(\[doc_\d+\])/g), [text]);
  return html`
    <div className="text-[15px] leading-relaxed text-ink whitespace-pre-wrap">
      ${parts.map((part, idx) => {
        const m = part.match(/^\[(doc_\d+)\]$/);
        if (m) {
          const docId = m[1];
          return html`
            <button
              key=${idx}
              type="button"
              onClick=${() => onSelectDoc(docId)}
              className="inline-flex items-center px-1.5 py-0.5 mx-0.5 rounded bg-coralSoft text-coral border border-coral/30 font-mono text-[11px] font-medium hover:bg-coral hover:text-white transition-colors"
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

function LangGraphCircuit({ steps, loading, abstained }) {
  const hops = steps || [];
  const slots = [0, 1, 2, 3];

  return html`
    <section id="circuit" className="py-12 border-b border-hairline bg-surface">
      <div className="max-w-6xl mx-auto px-4 sm:px-6">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-8">
          <div>
            <span className="font-mono text-[11px] uppercase tracking-widest text-muted">
              01 // LangGraph Architecture
            </span>
            <h2 className="font-serif text-3xl sm:text-4xl text-ink mt-1">
              Investigation <span className="italic text-tealDeep">Circuit</span>
            </h2>
          </div>
          <p className="text-sm text-muted max-w-md">
            A single LangGraph state machine loops between reasoning and FAISS retrieval tools until all multi-hop evidence is verified—or abstains.
          </p>
        </div>

        <!-- Circuit Chip Diagram (Inspired by ACM NITK "Our Yantras" layout) -->
        <div className="bg-cream/60 border border-hairline rounded-2xl p-6 sm:p-8">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
            <!-- Left Hops (Hop 1 & Hop 2) -->
            <div className="lg:col-span-4 flex flex-col gap-4">
              ${[0, 1].map((idx) => {
                const s = hops[idx];
                return html`
                  <div
                    key=${idx}
                    className=${`p-4 rounded-xl border transition-all ${
                      s
                        ? "bg-surface border-tealDeep/40 shadow-sm"
                        : "bg-surface/50 border-hairline opacity-65"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 mb-1">
                      <span className="font-mono text-[11px] uppercase text-tealDeep font-medium">
                        ${s ? `Hop ${s.step} · ${s.tool}` : `Hop ${idx + 1} · Standby`}
                      </span>
                      ${s?.docs_found?.length > 0 &&
                      html`
                        <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-tealSoft text-tealDeep">
                          ${s.docs_found.length} doc${s.docs_found.length > 1 ? "s" : ""}
                        </span>
                      `}
                    </div>
                    <div className="text-xs text-ink font-medium truncate">
                      ${s
                        ? s.args?.query || s.args?.doc_id || JSON.stringify(s.args)
                        : "Awaiting sub-query..."}
                    </div>
                  </div>
                `;
              })}
            </div>

            <!-- Center LangGraph Chip -->
            <div className="lg:col-span-4 flex flex-col items-center justify-center relative py-4">
              <svg viewBox="0 0 260 150" className="w-full max-w-[260px] h-auto">
                <!-- Left traces -->
                <path
                  d="M10 38 H72 V62 H86"
                  fill="none"
                  stroke=${hops[0] || loading ? "#D96B43" : "#C5CCC7"}
                  strokeWidth="2"
                  className=${loading ? "trace-active" : ""}
                />
                <path
                  d="M10 112 H72 V88 H86"
                  fill="none"
                  stroke=${hops[1] || loading ? "#0B3B3C" : "#C5CCC7"}
                  strokeWidth="2"
                  className=${loading ? "trace-active" : ""}
                />
                <!-- Right traces -->
                <path
                  d="M174 62 H188 V38 H250"
                  fill="none"
                  stroke=${hops[2] || loading ? "#0B3B3C" : "#C5CCC7"}
                  strokeWidth="2"
                  className=${loading ? "trace-active" : ""}
                />
                <path
                  d="M174 88 H188 V112 H250"
                  fill="none"
                  stroke=${hops.length > 0 ? "#D96B43" : "#C5CCC7"}
                  strokeWidth="2"
                  className=${loading ? "trace-active" : ""}
                />
                <!-- Central Chip -->
                <rect x="86" y="34" width="88" height="82" rx="12" fill="#0B3B3C" />
                <rect x="92" y="40" width="76" height="70" rx="8" fill="none" stroke="#88BDB9" strokeWidth="1" opacity="0.5" />
                <text x="130" y="70" textAnchor="middle" fill="#F5F4EE" fontSize="10" fontFamily="JetBrains Mono" fontWeight="500">
                  LANGGRAPH
                </text>
                <text x="130" y="86" textAnchor="middle" fill="#D96B43" fontSize="10" fontFamily="JetBrains Mono" fontWeight="500">
                  AGENT
                </text>
              </svg>
              <span className="font-mono text-[11px] text-muted mt-1">
                ${loading
                  ? "Looping Agent ↔ FAISS Tools..."
                  : hops.length > 0
                  ? `Completed in ${hops.length} hop${hops.length === 1 ? "" : "s"}`
                  : "ReAct StateGraph Ready"}
              </span>
            </div>

            <!-- Right Hops (Hop 3+ & Final Decision) -->
            <div className="lg:col-span-4 flex flex-col gap-4">
              <div
                className=${`p-4 rounded-xl border transition-all ${
                  hops[2]
                    ? "bg-surface border-tealDeep/40 shadow-sm"
                    : "bg-surface/50 border-hairline opacity-65"
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span className="font-mono text-[11px] uppercase text-tealDeep font-medium">
                    ${hops[2] ? `Hop ${hops[2].step} · ${hops[2].tool}` : "Hop 3+ · Follow-up"}
                  </span>
                  ${hops.length > 3 &&
                  html`
                    <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-tealSoft text-tealDeep">
                      +${hops.length - 3} more
                    </span>
                  `}
                </div>
                <div className="text-xs text-ink font-medium truncate">
                  ${hops[2]
                    ? hops[2].args?.query || hops[2].args?.doc_id || JSON.stringify(hops[2].args)
                    : "Optional bridge search..."}
                </div>
              </div>

              <div
                className=${`p-4 rounded-xl border transition-all ${
                  hops.length > 0
                    ? abstained
                      ? "bg-coralSoft border-coral/40"
                      : "bg-tealDeep text-cream border-tealDeep"
                    : "bg-surface/50 border-hairline opacity-65"
                }`}
              >
                <div className="font-mono text-[11px] uppercase tracking-wider opacity-80 mb-1">
                  Final Synthesis
                </div>
                <div className="text-xs font-medium">
                  ${hops.length === 0
                    ? "Grounded Brief or Abstention"
                    : abstained
                    ? "Abstained — Insufficient Evidence"
                    : "Evidence Verified & Cited"}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  `;
}

function App() {
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);
  const [allDocs, setAllDocs] = useState([]);
  const [category, setCategory] = useState("all");
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [drawerDoc, setDrawerDoc] = useState(null);
  const [showCorpus, setShowCorpus] = useState(false);

  useEffect(() => {
    fetch("/api/health").then((r) => r.json()).then(setHealth).catch(() => {});
    fetch("/api/samples").then((r) => r.json()).then(setSamples).catch(() => {});
    fetch("/api/documents").then((r) => r.json()).then(setAllDocs).catch(() => {});
  }, []);

  const filteredSamples = useMemo(() => {
    if (category === "all") return samples;
    return samples.filter((s) => s.question_type === category);
  }, [samples, category]);

  async function runInvestigate(customQuery) {
    const q = (customQuery ?? query).trim();
    if (!q || loading) return;
    if (customQuery !== undefined) setQuery(customQuery);
    setLoading(true);
    setError("");

    try {
      const res = await fetch("/api/investigate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Request failed (${res.status})`);
      }
      setResult(await res.json());
    } catch (e) {
      setError(e.message || "Investigation failed.");
    } finally {
      setLoading(false);
    }
  }

  async function openDoc(docId) {
    try {
      const res = await fetch(`/api/documents/${docId}`);
      if (res.ok) setDrawerDoc(await res.json());
    } catch (_) {}
  }

  return html`
    <div className="min-h-screen flex flex-col">
      <!-- Sticky Top Navigation -->
      <header className="sticky top-0 z-30 bg-cream/95 backdrop-blur border-b border-hairline">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-tealDeep text-cream flex items-center justify-center font-mono text-xs font-medium">
              N2
            </div>
            <div>
              <div className="font-mono text-xs font-medium tracking-wider uppercase text-ink">
                NexusAI · Task 2
              </div>
              <div className="text-[11px] text-muted hidden sm:block">
                Multi-Hop LangGraph Investigation Agent
              </div>
            </div>
          </div>

          <nav className="hidden md:flex items-center gap-6 text-sm text-muted">
            <a href="#investigate" className="hover:text-ink transition-colors">Investigate</a>
            <a href="#circuit" className="hover:text-ink transition-colors">Circuit</a>
            <a href="#evidence" className="hover:text-ink transition-colors">Evidence</a>
            <button
              type="button"
              onClick=${() => setShowCorpus(true)}
              className="hover:text-ink transition-colors"
            >
              Corpus (${allDocs.length})
            </button>
          </nav>

          <button
            type="button"
            onClick=${() => {
              const first = samples[0];
              if (first) runInvestigate(first.query);
            }}
            className="px-4 py-2 rounded-full bg-tealDeep text-cream text-xs font-medium hover:bg-tealDark transition-colors"
          >
            Run Sample →
          </button>
        </div>
      </header>

      <!-- Deep Teal Hero Section -->
      <section id="investigate" className="bg-tealDeep text-cream border-b border-tealDark">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 py-12 sm:py-16 grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
          <div className="lg:col-span-7 flex flex-col gap-5">
            <div className="inline-flex items-center gap-2 self-start px-3 py-1 rounded-full bg-tealDark/80 border border-white/10 font-mono text-[11px] uppercase tracking-wider text-tealSoft">
              <span>LangGraph · MultiHop-RAG</span>
              <span>·</span>
              <span>${health ? `${health.articles_count} Articles` : "Loading..."}</span>
            </div>

            <h1 className="font-serif text-4xl sm:text-5xl lg:text-[56px] leading-[1.06] tracking-tight">
              Multi-Hop <span className="italic text-[#F3D299]">Investigation</span> Agent
            </h1>

            <p className="text-sm sm:text-base text-tealSoft/90 max-w-xl leading-relaxed">
              Unlike single-shot RAG, this agent decomposes complex questions, performs sequential FAISS searches across documents, connects bridging entities, and grounds every claim in verified articles.
            </p>

            <!-- Query Input Bar -->
            <form
              onSubmit=${(e) => {
                e.preventDefault();
                runInvestigate();
              }}
              className="mt-2 bg-surface text-ink rounded-2xl p-2 pl-4 flex flex-col sm:flex-row items-stretch sm:items-center gap-2 shadow-lg"
            >
              <input
                type="text"
                value=${query}
                onChange=${(e) => setQuery(e.target.value)}
                placeholder="Ask a multi-hop question across the news corpus..."
                className="flex-1 bg-transparent text-sm py-2 focus:outline-none placeholder:text-muted/70"
              />
              <button
                type="submit"
                disabled=${loading || !query.trim()}
                className="px-5 py-2.5 rounded-xl bg-tealDeep text-cream text-xs font-medium hover:bg-tealDark disabled:opacity-40 transition-all shrink-0"
              >
                ${loading ? "Investigating..." : "Investigate →"}
              </button>
            </form>
          </div>

          <div className="lg:col-span-5 hidden sm:block">
            <${HeroArtwork} />
          </div>
        </div>
      </section>

      <!-- Sample Benchmark Pills -->
      <section className="bg-cream border-b border-hairline py-6">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 flex flex-col gap-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <span className="font-mono text-[11px] uppercase tracking-wider text-muted">
              Sample MultiHop-RAG Queries
            </span>
            <div className="flex flex-wrap gap-1.5">
              ${CATEGORIES.map(
                (c) => html`
                  <button
                    key=${c.id}
                    type="button"
                    onClick=${() => setCategory(c.id)}
                    className=${`px-3 py-1 rounded-full font-mono text-[11px] transition-colors ${
                      category === c.id
                        ? "bg-tealDeep text-cream"
                        : "bg-surface border border-hairline text-muted hover:text-ink"
                    }`}
                  >
                    ${c.label}
                  </button>
                `
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5">
            ${filteredSamples.slice(0, 6).map(
              (s) => html`
                <button
                  key=${s.query_id}
                  type="button"
                  onClick=${() => runInvestigate(s.query)}
                  className="text-left p-3 rounded-xl bg-surface border border-hairline hover:border-tealDeep/40 hover:shadow-sm transition-all flex flex-col gap-1.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className=${`font-mono text-[10px] px-2 py-0.5 rounded-full border ${
                        TYPE_BADGES[s.question_type] || "bg-cream text-muted"
                      }`}
                    >
                      ${s.question_type.replace("_query", "").toUpperCase()}
                    </span>
                    <span className="font-mono text-[10px] text-muted">${s.query_id}</span>
                  </div>
                  <p className="text-xs font-medium text-ink line-clamp-2 leading-snug">
                    ${s.query}
                  </p>
                </button>
              `
            )}
          </div>
        </div>
      </section>

      <!-- Interactive LangGraph Circuit -->
      <${LangGraphCircuit}
        steps=${result?.steps}
        loading=${loading}
        abstained=${result?.abstained}
      />

      <!-- Results: Grounded Answer + Hop Trace + Cited Articles -->
      <section id="evidence" className="flex-1 py-12">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 flex flex-col gap-8">
          ${error &&
          html`
            <div className="p-4 rounded-xl bg-coralSoft border border-coral/30 text-coral text-sm">
              ${error}
            </div>
          `}

          ${result
            ? html`
                <!-- Grounded Answer Card -->
                <article className="bg-surface border border-hairline rounded-2xl p-6 sm:p-8 shadow-sm flex flex-col gap-5">
                  <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-hairline">
                    <div className="flex items-center gap-2.5">
                      ${result.abstained
                        ? html`
                            <span className="px-3 py-1 rounded-full font-mono text-[11px] font-medium bg-coralSoft text-coral border border-coral/30">
                              INSUFFICIENT EVIDENCE · ABSTAINED
                            </span>
                          `
                        : html`
                            <span className="px-3 py-1 rounded-full font-mono text-[11px] font-medium bg-tealSoft text-tealDeep">
                              GROUNDED INVESTIGATION BRIEF
                            </span>
                          `}
                    </div>
                    <div className="font-mono text-xs text-muted">
                      ${result.total_hops} tool hop${result.total_hops === 1 ? "" : "s"} · ${result.latency_ms} ms
                    </div>
                  </div>

                  <${CitedText} text=${result.answer} onSelectDoc=${openDoc} />

                  <!-- Detailed Hop Log -->
                  ${result.steps?.length > 0 &&
                  html`
                    <div className="pt-4 border-t border-hairline flex flex-col gap-2.5">
                      <h3 className="font-mono text-[11px] uppercase tracking-wider text-muted">
                        Step-by-Step Tool Execution Log
                      </h3>
                      <div className="flex flex-col gap-2">
                        ${result.steps.map(
                          (s) => html`
                            <div
                              key=${s.step}
                              className="p-3 rounded-xl bg-cream/70 border border-hairline flex flex-col gap-1"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <span className="font-mono text-xs font-medium text-tealDeep">
                                  Hop ${s.step}: ${s.tool}(${JSON.stringify(s.args)})
                                </span>
                                <div className="flex flex-wrap gap-1">
                                  ${s.docs_found.map(
                                    (did) => html`
                                      <button
                                        key=${did}
                                        type="button"
                                        onClick=${() => openDoc(did)}
                                        className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-surface border border-hairline text-coral hover:border-coral"
                                      >
                                        ${did}
                                      </button>
                                    `
                                  )}
                                </div>
                              </div>
                              <p className="text-xs text-muted line-clamp-2">${s.output_preview}</p>
                            </div>
                          `
                        )}
                      </div>
                    </div>
                  `}
                </article>

                <!-- Cited Source Bento Cards (with Geometric Headers) -->
                ${result.citations?.length > 0 &&
                html`
                  <div className="flex flex-col gap-4">
                    <div>
                      <span className="font-mono text-[11px] uppercase tracking-wider text-muted">
                        02 // Supporting Evidence
                      </span>
                      <h2 className="font-serif text-3xl text-ink">
                        Cited Source <span className="italic text-tealDeep">Documents</span>
                      </h2>
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
                      ${result.citations.map(
                        (c, idx) => html`
                          <div
                            key=${c.doc_id}
                            className="bg-surface border border-hairline rounded-2xl overflow-hidden flex flex-col justify-between hover:shadow-md transition-shadow"
                          >
                            <div>
                              <${CardPattern} variant=${idx} />
                              <div className="p-5 flex flex-col gap-2">
                                <div className="flex items-center justify-between font-mono text-[11px] text-muted">
                                  <span className="text-coral font-medium">${c.doc_id}</span>
                                  <span>${c.source}</span>
                                </div>
                                <h3 className="font-serif text-xl text-ink leading-snug">
                                  ${c.title}
                                </h3>
                                <p className="font-mono text-[11px] text-muted">
                                  Published: ${c.published_at || "N/A"}
                                </p>
                              </div>
                            </div>
                            <div className="px-5 py-3 border-t border-hairline flex items-center justify-between">
                              <button
                                type="button"
                                onClick=${() => openDoc(c.doc_id)}
                                className="font-mono text-xs text-tealDeep font-medium hover:underline"
                              >
                                Read Article →
                              </button>
                              ${c.url &&
                              html`
                                <a
                                  href=${c.url}
                                  target="_blank"
                                  rel="noreferrer"
                                  className="font-mono text-[11px] text-muted hover:text-ink"
                                >
                                  Source ↗
                                </a>
                              `}
                            </div>
                          </div>
                        `
                      )}
                    </div>
                  </div>
                `}
              `
            : html`
                <div className="bg-surface border border-dashed border-hairline rounded-2xl p-12 text-center flex flex-col items-center gap-2">
                  <p className="font-serif text-3xl text-ink">
                    Ready to Investigate
                  </p>
                  <p className="text-sm text-muted max-w-md">
                    Pick any MultiHop-RAG query above or ask your own question. Watch the LangGraph circuit execute sequential searches and synthesize a cited brief.
                  </p>
                </div>
              `}
        </div>
      </section>

      <!-- Deep Teal Footer (Matching Video Layout) -->
      <footer className="bg-tealDeep text-cream border-t border-tealDark py-10">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-6">
          <div>
            <div className="font-serif text-2xl">NexusAI · Investigation Agent</div>
            <p className="text-xs text-tealSoft/80 mt-1">
              Built with LangGraph, FAISS, Sentence Transformers & Groq (${health?.llm_model || "openai/gpt-oss-120b"}).
            </p>
          </div>
          <div className="flex items-center gap-4 font-mono text-xs text-tealSoft">
            <a href="#investigate" className="hover:text-white">Investigate</a>
            <a href="#circuit" className="hover:text-white">Circuit</a>
            <button type="button" onClick=${() => setShowCorpus(true)} className="hover:text-white">
              Corpus
            </button>
          </div>
        </div>
      </footer>

      <!-- Slide-Over Document Reader -->
      ${drawerDoc &&
      html`
        <div
          className="fixed inset-0 z-50 bg-ink/40 backdrop-blur-[1px] flex justify-end"
          onClick=${() => setDrawerDoc(null)}
        >
          <div
            className="w-full max-w-xl bg-surface h-full shadow-2xl border-l border-hairline p-6 overflow-y-auto scrollbar-thin flex flex-col gap-4"
            onClick=${(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-4 pb-3 border-b border-hairline">
              <div>
                <div className="font-mono text-xs text-muted flex items-center gap-2">
                  <span className="text-coral font-medium">${drawerDoc.doc_id}</span>
                  <span>·</span>
                  <span>${drawerDoc.source}</span>
                  <span>·</span>
                  <span>${drawerDoc.published_at}</span>
                </div>
                <h2 className="font-serif text-2xl text-ink mt-1">${drawerDoc.title}</h2>
              </div>
              <button
                type="button"
                onClick=${() => setDrawerDoc(null)}
                className="px-3 py-1 rounded-full border border-hairline text-xs font-mono hover:bg-cream"
              >
                Close
              </button>
            </div>
            <div className="text-sm leading-relaxed text-ink whitespace-pre-wrap">
              ${drawerDoc.body}
            </div>
            ${drawerDoc.url &&
            html`
              <a
                href=${drawerDoc.url}
                target="_blank"
                rel="noreferrer"
                className="pt-3 border-t border-hairline font-mono text-xs text-tealDeep hover:underline break-all"
              >
                ${drawerDoc.url} ↗
              </a>
            `}
          </div>
        </div>
      `}

      <!-- Corpus Browser Modal -->
      ${showCorpus &&
      html`
        <div
          className="fixed inset-0 z-50 bg-ink/40 backdrop-blur-[1px] flex items-center justify-center p-4"
          onClick=${() => setShowCorpus(false)}
        >
          <div
            className="w-full max-w-3xl max-h-[80vh] bg-surface rounded-2xl border border-hairline shadow-2xl flex flex-col overflow-hidden"
            onClick=${(e) => e.stopPropagation()}
          >
            <div className="px-6 py-4 border-b border-hairline flex items-center justify-between bg-tealDeep text-cream">
              <h2 className="font-serif text-2xl">MultiHop-RAG Corpus (${allDocs.length} Articles)</h2>
              <button
                type="button"
                onClick=${() => setShowCorpus(false)}
                className="px-3 py-1 rounded-full border border-white/20 text-xs font-mono hover:bg-tealDark"
              >
                Close
              </button>
            </div>
            <div className="p-4 overflow-y-auto scrollbar-thin divide-y divide-hairline">
              ${allDocs.map(
                (d) => html`
                  <div key=${d.doc_id} className="py-3 flex items-center justify-between gap-4">
                    <div>
                      <div className="flex items-center gap-2 font-mono text-[11px] text-muted">
                        <span className="text-coral font-medium">${d.doc_id}</span>
                        <span>${d.source}</span>
                        <span>·</span>
                        <span>${d.published_at}</span>
                      </div>
                      <div className="text-sm font-medium text-ink">${d.title}</div>
                    </div>
                    <button
                      type="button"
                      onClick=${() => {
                        setShowCorpus(false);
                        openDoc(d.doc_id);
                      }}
                      className="shrink-0 px-3 py-1 rounded-full border border-hairline text-xs font-mono hover:bg-cream"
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
