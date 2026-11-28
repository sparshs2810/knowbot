import { useState } from "react";
import { api, usePoll } from "../api";
import { ActiveJobs, Badge, Field, JobView, statusTone } from "../components";

type Source = {
  id: number; kind: string; name: string; category: string; config: any; license?: string; status: string;
  last_synced_at?: string; last_result?: Record<string, number> | null; doc_count: number; chunk_count: number;
};
type Preset = { id: string; kind: string; category: string; name: string };
type Doc = { id: number; title: string; url?: string; license?: string; chars: number; chunks: number; updated_at: string };

const CATEGORIES = ["general", "supreme_court", "movies", "science", "history", "technology"];
const KINDS: Record<string, string> = {
  wikipedia: "Wikipedia articles", oyez: "Supreme Court cases (Oyez)", courtlistener: "Supreme Court opinions (CourtListener, free token)",
  indian_sc: "Supreme Court of India judgments (full text, AWS Open Data)",
  arxiv: "Research papers (arXiv)", wikidata_films: "Movies (Wikidata + Wikipedia)", onthisday: "History: on this day (Wikimedia)",
  web: "Crawl a website (respects robots.txt)",
};

export default function Knowledge({ status }: { status: any }) {
  const { data, reload } = usePoll<{ sources: Source[]; stats: any }>("/knowledge/sources", 4000);
  const { data: presets } = usePoll<Preset[]>("/knowledge/presets", 600000);
  const [jobIds, setJobIds] = useState<number[]>([]);
  const [error, setError] = useState<string>();
  const [docsFor, setDocsFor] = useState<number | null>(null);
  const existing = new Set((data?.sources || []).map((s) => s.name));

  const track = (r: { job_id?: number | null }) => r.job_id && setJobIds((j) => [r.job_id!, ...j]);
  const run = async (fn: () => Promise<any>) => {
    setError(undefined);
    try {
      track(await fn());
      reload();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <div className="page">
      <header className="page-head">
        <h1>Knowledge</h1>
        {data && (
          <div className="stats">
            <div><b>{data.stats.documents}</b><span>documents</span></div>
            <div><b>{data.stats.chunks}</b><span>chunks</span></div>
            <div><b>{data.stats.vectors}</b><span>vectors</span></div>
          </div>
        )}
      </header>
      {status?.user_agent_is_default && (
        <div className="notice">Wikimedia asks API users to identify themselves. Set <code>KB_USER_AGENT</code> in <code>knowbot/.env</code> to
          something like <code>KnowBot/0.1 (you@example.com) python-httpx/0.28</code> if you fetch a lot.</div>
      )}
      {error && <div className="notice warn">{error}</div>}
      <ActiveJobs onChange={reload} />
      {jobIds.length > 0 && <div className="finished-jobs">{jobIds.slice(0, 6).map((id) => <JobView key={id} id={id} onlyFinished onDone={() => reload()} />)}</div>}

      <section className="card">
        <h3>Starter packs</h3>
        <p className="muted small">Free, keyless sources for each topic. Every document keeps its URL and license for citations.</p>
        <div className="grid presets">
          {(presets || []).map((p) => (
            <div key={p.id} className="preset">
              <div><Badge>{p.category.replace("_", " ")}</Badge></div>
              <div className="preset-name">{p.name}</div>
              <button disabled={existing.has(p.name)} onClick={() => run(() => api(`/knowledge/presets/${p.id}`, { method: "POST" }))}>
                {existing.has(p.name) ? "Added" : "Add & sync"}
              </button>
            </div>
          ))}
        </div>
      </section>

      <div className="grid two">
        <AddSource onAdded={(r) => run(async () => r)} courtlistener={status?.courtlistener_configured} />
        <Upload onUploaded={(r) => run(async () => r)} />
      </div>

      <section className="card">
        <div className="row between">
          <h3>Sources</h3>
          <button className="link" onClick={() => run(() => api("/knowledge/rebuild", { method: "POST" }))}>Rebuild vector index</button>
        </div>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Name</th><th>Type</th><th>Category</th><th>Docs</th><th>Chunks</th><th>Status</th><th>Last sync</th><th /></tr></thead>
            <tbody>
              {(data?.sources || []).map((s) => (
                <tr key={s.id}>
                  <td><button className="link" onClick={() => setDocsFor(docsFor === s.id ? null : s.id)}>{s.name}</button>
                    <div className="muted small">{s.license}</div></td>
                  <td className="small">{s.kind}</td>
                  <td className="small">{s.category}</td>
                  <td>{s.doc_count}</td>
                  <td>{s.chunk_count}</td>
                  <td><Badge tone={statusTone(s.status)}>{s.status}</Badge></td>
                  <td className="small muted">{s.last_synced_at ? new Date(s.last_synced_at).toLocaleString() : "—"}
                    {s.last_result && <div>+{s.last_result.added} new, {s.last_result.updated} updated, {s.last_result.unchanged} same</div>}</td>
                  <td className="actions">
                    <button onClick={() => run(() => api(`/knowledge/sources/${s.id}/sync`, { method: "POST" }))} disabled={s.status === "syncing"}>Refresh</button>
                    <button className="danger" onClick={() => confirm(`Delete "${s.name}" and its ${s.doc_count} documents from the knowledge base?`) &&
                      run(() => api(`/knowledge/sources/${s.id}`, { method: "DELETE" }))}>Delete</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {docsFor && <Documents sourceId={docsFor} />}
      </section>

      <SearchTester />
    </div>
  );
}

function Documents({ sourceId }: { sourceId: number }) {
  const { data, reload } = usePoll<Doc[]>(`/knowledge/sources/${sourceId}/documents`, 60000);
  return (
    <div className="docs">
      <h4>Documents</h4>
      {(data || []).map((d) => (
        <div key={d.id} className="doc row between">
          <span>{d.url ? <a href={d.url} target="_blank" rel="noreferrer">{d.title}</a> : d.title}</span>
          <span className="row gap muted small">{d.chunks} chunks · {(d.chars / 1000).toFixed(1)}k chars · updated {new Date(d.updated_at).toLocaleDateString()}
            <button className="icon" aria-label={`Remove ${d.title}`} title="Remove from knowledge base"
              onClick={async () => { if (confirm(`Remove "${d.title}" from the knowledge base?`)) { await api(`/knowledge/documents/${d.id}`, { method: "DELETE" }); reload(); } }}>×</button>
          </span>
        </div>
      ))}
    </div>
  );
}

function AddSource({ onAdded, courtlistener }: { onAdded: (r: any) => void; courtlistener?: boolean }) {
  const [kind, setKind] = useState("wikipedia");
  const [name, setName] = useState("");
  const [category, setCategory] = useState("general");
  const [f, setF] = useState<Record<string, string>>({});
  const [err, setErr] = useState<string>();
  const set = (k: string) => (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement>) => setF({ ...f, [k]: e.target.value });
  const num = (k: string, d: number) => Number(f[k] || d);

  const config = (): any => {
    switch (kind) {
      case "wikipedia": return { titles: (f.titles || "").split("\n").filter(Boolean), search: f.search || undefined, limit: num("limit", 10) };
      case "oyez": return { terms: (f.terms || "2023").split(/[,\s]+/).filter(Boolean), limit_per_term: num("limit", 20) };
      case "courtlistener": return { query: f.query || "", limit: num("limit", 10) };
      case "indian_sc": return f.all === "yes"
        ? { years: "all", limit_per_year: 0, max_pages: num("pages", 60), bulk: true, skip_existing: true, query: f.query || undefined, ocr: f.ocr || "off" }
        : { years: (f.years || "2024").split(/[,\s]+/).filter(Boolean).map(Number), limit_per_year: num("limit", 15),
            query: f.query || undefined, max_pages: num("pages", 30), bulk: num("limit", 15) === 0 || num("limit", 15) > 100, skip_existing: true,
            ocr: f.ocr || "off" };
      case "arxiv": return { query: f.query || "", category: f.category || undefined, limit: num("limit", 20), sort: f.sort || "relevance" };
      case "wikidata_films": return { year_from: num("y0", 2023), year_to: num("y1", 2024), limit: num("limit", 25), min_sitelinks: num("links", 30), include_wikipedia: f.plot !== "no" };
      case "onthisday": return { days: num("days", 7), start: f.start || undefined };
      case "web": return { url: f.url || "", max_pages: num("pages", 20), max_depth: num("depth", 1), path_prefix: f.prefix || "",
                           include_pdfs: f.pdfs !== "no", ocr: f.ocr || "auto" };
    }
  };

  const submit = async () => {
    setErr(undefined);
    try {
      onAdded(await api("/knowledge/sources", { method: "POST", json: { kind, name: name || KINDS[kind], category, config: config() } }));
      setF({});
      setName("");
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  return (
    <section className="card">
      <h3>Add a source</h3>
      <div className="form">
        <Field label="Type">
          <select value={kind} onChange={(e) => setKind(e.target.value)}>
            {Object.entries(KINDS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </Field>
        <div className="grid two tight">
          <Field label="Name"><input value={name} onChange={(e) => setName(e.target.value)} placeholder={KINDS[kind]} /></Field>
          <Field label="Category">
            <select value={category} onChange={(e) => setCategory(e.target.value)}>{CATEGORIES.map((c) => <option key={c}>{c}</option>)}</select>
          </Field>
        </div>
        {kind === "wikipedia" && <>
          <Field label="Article titles (one per line)"><textarea rows={3} value={f.titles || ""} onChange={set("titles")} placeholder={"Alan Turing\nMoon landing"} /></Field>
          <div className="grid two tight">
            <Field label="…or search query"><input value={f.search || ""} onChange={set("search")} placeholder="history of computing" /></Field>
            <Field label="Max search results"><input type="number" value={f.limit || 10} onChange={set("limit")} /></Field>
          </div>
        </>}
        {kind === "oyez" && <div className="grid two tight">
          <Field label="Court terms" hint="e.g. 2021, 2022, 2023"><input value={f.terms || ""} onChange={set("terms")} placeholder="2023" /></Field>
          <Field label="Cases per term"><input type="number" value={f.limit || 20} onChange={set("limit")} /></Field>
        </div>}
        {kind === "courtlistener" && <>
          {!courtlistener && <div className="notice warn small">Needs a free CourtListener token: set COURTLISTENER_TOKEN in knowbot/.env and restart the server.</div>}
          <div className="grid two tight">
            <Field label="Search query"><input value={f.query || ""} onChange={set("query")} placeholder="first amendment free speech" /></Field>
            <Field label="Max opinions"><input type="number" value={f.limit || 10} onChange={set("limit")} /></Field>
          </div>
        </>}
        {kind === "indian_sc" && <>
          <Field label="Scope">
            <select value={f.all || "no"} onChange={set("all")}>
              <option value="no">Selected years</option>
              <option value="yes">Everything, 1950–present (~43,600 judgments, several hours)</option>
            </select>
          </Field>
          <div className="grid two tight">
            {f.all !== "yes" && <>
              <Field label="Years" hint="1950 onward, e.g. 2023, 2024"><input value={f.years || ""} onChange={set("years")} placeholder="2024" /></Field>
              <Field label="Judgments per year" hint="newest first; 0 = all"><input type="number" value={f.limit ?? 15} onChange={set("limit")} /></Field>
            </>}
            <Field label="Only parties/summary containing" hint="optional, e.g. union of india"><input value={f.query || ""} onChange={set("query")} /></Field>
            <Field label="Max pages per judgment"><input type="number" value={f.pages || 30} onChange={set("pages")} /></Field>
            <Field label="OCR scanned judgments" hint="almost all have text; Auto also retries ones that had none">
              <select value={f.ocr || "off"} onChange={set("ocr")}>
                <option value="off">Off (fastest)</option>
                <option value="auto">Auto: only pages with no text</option>
              </select>
            </Field>
          </div>
          <p className="muted small">Full judgment text from the CC-BY-4.0 "Indian Supreme Court Judgments" open dataset (Dattam Labs). No key needed.</p>
        </>}
        {kind === "arxiv" && <div className="grid two tight">
          <Field label="Query"><input value={f.query || ""} onChange={set("query")} placeholder="protein folding" /></Field>
          <Field label="Category" hint="e.g. cs.AI, physics.optics, q-bio"><input value={f.category || ""} onChange={set("category")} /></Field>
          <Field label="Max papers"><input type="number" value={f.limit || 20} onChange={set("limit")} /></Field>
          <Field label="Sort"><select value={f.sort || "relevance"} onChange={set("sort")}><option value="relevance">Relevance</option><option value="submittedDate">Newest</option></select></Field>
        </div>}
        {kind === "wikidata_films" && <div className="grid two tight">
          <Field label="Released from year"><input type="number" value={f.y0 || 2023} onChange={set("y0")} /></Field>
          <Field label="to year"><input type="number" value={f.y1 || 2024} onChange={set("y1")} /></Field>
          <Field label="Max films"><input type="number" value={f.limit || 25} onChange={set("limit")} /></Field>
          <Field label="Min. popularity" hint="Wikipedia language editions"><input type="number" value={f.links || 30} onChange={set("links")} /></Field>
          <Field label="Also fetch Wikipedia article"><select value={f.plot || "yes"} onChange={set("plot")}><option value="yes">Yes (plot, reception)</option><option value="no">No (facts only)</option></select></Field>
        </div>}
        {kind === "onthisday" && <div className="grid two tight">
          <Field label="Start date" hint="blank = today"><input type="date" value={f.start || ""} onChange={set("start")} /></Field>
          <Field label="Number of days"><input type="number" value={f.days || 7} onChange={set("days")} /></Field>
        </div>}
        {kind === "web" && <>
          <Field label="Start URL"><input value={f.url || ""} onChange={set("url")} placeholder="https://example.org/docs/" /></Field>
          <div className="grid two tight">
            <Field label="Max pages"><input type="number" value={f.pages || 20} onChange={set("pages")} /></Field>
            <Field label="Link depth"><input type="number" value={f.depth || 1} onChange={set("depth")} /></Field>
            <Field label="Only paths starting with" hint="optional, e.g. /docs/"><input value={f.prefix || ""} onChange={set("prefix")} /></Field>
            <Field label="Linked PDFs on the site">
              <select value={f.pdfs || "yes"} onChange={set("pdfs")}><option value="yes">Read them too</option><option value="no">Skip</option></select>
            </Field>
            {f.pdfs !== "no" && <OcrSelect value={f.ocr || "auto"} onChange={(v) => setF({ ...f, ocr: v })} />}
          </div>
          <p className="muted small">The crawler stays on the same site, obeys robots.txt and crawl-delay, and waits at least 1 s between pages.
            Only crawl sites whose terms allow it.</p>
        </>}
        {err && <div className="notice warn">{err}</div>}
        <button className="primary" onClick={submit}>Add & sync</button>
      </div>
    </section>
  );
}

function OcrSelect({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  return (
    <Field label="OCR for scanned PDFs" hint="reads text from page images">
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="auto">Auto: only pages with no text</option>
        <option value="force">Every page (text layer is garbled)</option>
        <option value="off">Off (fastest)</option>
      </select>
    </Field>
  );
}

function Upload({ onUploaded }: { onUploaded: (r: any) => void }) {
  const [category, setCategory] = useState("general");
  const [ocr, setOcr] = useState("auto");
  const [err, setErr] = useState<string>();
  const [drag, setDrag] = useState(false);
  const upload = async (files: FileList | null) => {
    setErr(undefined);
    for (const file of Array.from(files || [])) {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("category", category);
      fd.append("ocr", ocr);
      try {
        onUploaded(await api("/knowledge/upload", { method: "POST", body: fd }));
      } catch (e) {
        setErr(`${file.name}: ${(e as Error).message}`);
      }
    }
  };
  return (
    <section className="card">
      <h3>Upload documents</h3>
      <div className="grid two tight">
        <Field label="Category"><select value={category} onChange={(e) => setCategory(e.target.value)}>{CATEGORIES.map((c) => <option key={c}>{c}</option>)}</select></Field>
        <OcrSelect value={ocr} onChange={setOcr} />
      </div>
      <label className={`drop ${drag ? "drag" : ""}`} onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); upload(e.dataTransfer.files); }}>
        <input type="file" multiple accept=".pdf,.docx,.txt,.md,.html,.htm" onChange={(e) => upload(e.target.files)} hidden />
        <strong>Drop files or click to choose</strong>
        <span className="muted small">PDF, DOCX, TXT, Markdown, HTML · everything is read locally; scanned PDF pages are OCR'd on the CPU (about 1–3 s per page)</span>
      </label>
      {err && <div className="notice warn">{err}</div>}
    </section>
  );
}

function SearchTester() {
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<any[] | null>(null);
  return (
    <section className="card">
      <h3>Test retrieval</h3>
      <p className="muted small">See which stored chunks the chatbot would use for a question.</p>
      <div className="row gap">
        <input className="grow" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Who wrote the majority opinion in Dobbs?"
          onKeyDown={async (e) => e.key === "Enter" && q && setHits(await api(`/knowledge/search?q=${encodeURIComponent(q)}`))} />
        <button onClick={async () => q && setHits(await api(`/knowledge/search?q=${encodeURIComponent(q)}`))}>Search</button>
      </div>
      {hits && hits.length === 0 && <p className="muted">No chunk passed the relevance threshold — the chatbot would say it doesn't know.</p>}
      {hits?.map((h, i) => (
        <div key={h.id} className="hit">
          <div className="row between"><strong>[{i + 1}] {h.title}</strong><span className="muted small">similarity {h.similarity.toFixed(2)} · score {h.score.toFixed(2)}</span></div>
          <p className="small">{h.text.slice(0, 300)}…</p>
        </div>
      ))}
    </section>
  );
}
