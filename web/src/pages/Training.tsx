import { useEffect, useState } from "react";
import { api, usePoll } from "../api";
import { Badge, Field, JobView, Progress, statusTone } from "../components";

type DatasetInfo = { name: string; created_at: string; teacher: string; chunks_sampled: number; documents: number; train: number; val: number; stats: Record<string, number> };
type Metric = { step: number; epoch: number; loss?: number; eval_loss?: number; learning_rate?: number; gpu_mem_gb?: number };
type EvalResult = Record<string, { n: number; citation_rate: number; correct_source_rate: number; answer_f1: number; false_refusal_rate: number; refusal_accuracy: number | null; avg_words: number; avg_seconds: number; copy_rate?: number; faithfulness?: number | null; samples: any[] }>;
type Run = {
  run_id: string; status: string; config: any; dataset_dir: string; dataset?: any; total_steps?: number; final_eval_loss?: number; train_seconds?: number;
  peak_gpu_mem_gb?: number; gpu?: any; error?: string; has_adapter: boolean; has_checkpoints: boolean; export?: any;
  evals: { models: string[]; created_at: string; results: EvalResult }[]; metrics?: Metric[]; log_tail?: string; trainable_params?: number;
};
type Base = { hf_id: string; ollama_template_from: string; vram_gb: number; note: string };

export default function Training() {
  const { data: datasets, reload: reloadDs } = usePoll<DatasetInfo[]>("/datasets", 15000);
  const { data: runs, reload: reloadRuns } = usePoll<Run[]>("/training/runs", 4000);
  const { data: bases } = usePoll<Base[]>("/training/bases", 600000);
  const { data: hw } = usePoll<any>("/hardware", 600000);
  const [jobIds, setJobIds] = useState<number[]>([]);
  const [error, setError] = useState<string>();
  const [selected, setSelected] = useState<string | null>(null);
  const [preview, setPreview] = useState<{ name: string; rows: any[] } | null>(null);

  const [dsForm, setDsForm] = useState<{ max_chunks: number; qa_per_chunk: number; refusal_ratio: number; source_ids: number[]; extend: string }>(
    { max_chunks: 150, qa_per_chunk: 2, refusal_ratio: 0.15, source_ids: [], extend: "" });
  const { data: srcData } = usePoll<{ sources: { id: number; name: string; doc_count: number }[] }>("/knowledge/sources", 30000);
  const [trainForm, setTrainForm] = useState({ dataset: "", base_model: "Qwen/Qwen2.5-1.5B-Instruct", epochs: 2, learning_rate: 0.0002, lora_r: 16, max_steps: -1 });
  useEffect(() => {
    if (datasets?.length && !trainForm.dataset) setTrainForm((f) => ({ ...f, dataset: datasets[0].name }));
  }, [datasets, trainForm.dataset]);
  useEffect(() => {
    if (runs?.length && !selected) setSelected(runs[0].run_id);
  }, [runs, selected]);

  const act = async (fn: () => Promise<any>) => {
    setError(undefined);
    try {
      const r = await fn();
      if (r?.job_id) setJobIds((j) => [r.job_id, ...j]);
      if (r?.run_id) setSelected(r.run_id);
      reloadRuns();
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const canTrain = hw?.recommendations?.can_finetune;

  return (
    <div className="page">
      <header className="page-head">
        <h1>QLoRA training</h1>
        <span className="muted small">{hw?.recommendations?.finetune_note}</span>
      </header>
      {error && <div className="notice warn">{error}</div>}
      {jobIds.length > 0 && <div className="card">{jobIds.slice(0, 4).map((id) => <JobView key={id} id={id} onDone={() => { reloadDs(); reloadRuns(); }} />)}</div>}

      <section className="card">
        <h3>1 · Build a training dataset from your knowledge</h3>
        <p className="muted small">A local teacher model writes questions, answers, summaries and detailed explanations from your stored chunks.
          Every output is checked against the source text (unsupported claims, wrong numbers, vague questions and duplicates are dropped).
          Examples use the exact chat prompt, with distractor sources and "not in sources" refusal cases, so the model learns to cite and not guess.</p>
        <div className="row gap wrap">
          <Field label="Chunks to sample"><input type="number" value={dsForm.max_chunks} onChange={(e) => setDsForm({ ...dsForm, max_chunks: +e.target.value })} /></Field>
          <Field label="Q&A per chunk"><input type="number" min={1} max={4} value={dsForm.qa_per_chunk} onChange={(e) => setDsForm({ ...dsForm, qa_per_chunk: +e.target.value })} /></Field>
          <Field label="Refusal share"><input type="number" step={0.05} min={0} max={0.5} value={dsForm.refusal_ratio} onChange={(e) => setDsForm({ ...dsForm, refusal_ratio: +e.target.value })} /></Field>
          <Field label="Add to existing dataset" hint="copies its examples in">
            <select value={dsForm.extend} onChange={(e) => setDsForm({ ...dsForm, extend: e.target.value })}>
              <option value="">No (new dataset)</option>
              {(datasets || []).map((d) => <option key={d.name} value={d.name}>{d.name} ({d.train})</option>)}
            </select>
          </Field>
          <button className="primary" onClick={() => act(() => api("/datasets", { method: "POST", json: {
            ...dsForm, source_ids: dsForm.source_ids.length ? dsForm.source_ids : null, extend: dsForm.extend || null } }))}>Generate dataset</button>
        </div>
        <details className="small">
          <summary>Only use some sources ({dsForm.source_ids.length ? `${dsForm.source_ids.length} selected` : "all"})</summary>
          <div className="checks">
            {(srcData?.sources || []).filter((s) => s.doc_count > 0).map((s) => (
              <label key={s.id} className="check">
                <input type="checkbox" checked={dsForm.source_ids.includes(s.id)}
                  onChange={(e) => setDsForm({ ...dsForm, source_ids: e.target.checked ? [...dsForm.source_ids, s.id] : dsForm.source_ids.filter((x) => x !== s.id) })} />
                {s.name}
              </label>
            ))}
          </div>
        </details>
        <p className="muted small">Takes roughly 5–8 s per chunk with qwen2.5:7b on this GPU.</p>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Dataset</th><th>Train</th><th>Val</th><th>Mix</th><th>Rejected by filters</th><th /></tr></thead>
            <tbody>
              {(datasets || []).map((d) => {
                const rejected = Object.entries(d.stats).filter(([k]) => k.startsWith("rejected") || k.endsWith("dropped") || k === "teacher_error");
                return (
                  <tr key={d.name}>
                    <td>{d.name}<div className="muted small">{d.documents} docs · {d.chunks_sampled} chunks · teacher {d.teacher}</div></td>
                    <td>{d.train}</td><td>{d.val}</td>
                    <td className="small">{["qa", "summary", "detailed", "refusal"].map((k) => `${k} ${d.stats[k] || 0}`).join(" · ")}</td>
                    <td className="small muted">{rejected.map(([k, v]) => `${k.replace("rejected_", "")} ${v}`).join(" · ") || "none"}</td>
                    <td><button className="link" onClick={async () => setPreview(preview?.name === d.name ? null : { name: d.name, rows: await api(`/datasets/${d.name}/samples`) })}>
                      {preview?.name === d.name ? "Hide" : "Samples"}</button></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {preview && (
          <div className="samples">
            {preview.rows.map((r, i) => (
              <div key={i} className="sample">
                <Badge tone="info">{r.kind}</Badge> <span className="muted small">{r.n_sources} sources in prompt</span>
                <p><b>Q:</b> {r.question}</p>
                <pre>{r.answer}</pre>
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="card">
        <h3>2 · Fine-tune with QLoRA</h3>
        <p className="muted small">4-bit NF4 base + LoRA adapters (PEFT), loss only on answers, gradient checkpointing, paged 8-bit AdamW,
          checkpoints every 25 steps (resumable), best checkpoint by validation loss.</p>
        {!canTrain && <div className="notice warn">No suitable NVIDIA GPU detected — training needs CUDA and ≥ 6 GB VRAM.</div>}
        <p className="muted small">Starting a run unloads Ollama models from the GPU. Avoid chatting while it trains: loading a chat model
          into VRAM can make training run out of memory (you can resume from the last checkpoint if that happens).</p>
        <div className="row gap wrap">
          <Field label="Dataset">
            <select value={trainForm.dataset} onChange={(e) => setTrainForm({ ...trainForm, dataset: e.target.value })}>
              {(datasets || []).map((d) => <option key={d.name} value={d.name}>{d.name} ({d.train})</option>)}
            </select>
          </Field>
          <Field label="Base model">
            <select value={trainForm.base_model} onChange={(e) => setTrainForm({ ...trainForm, base_model: e.target.value })}>
              {(bases || []).map((b) => <option key={b.hf_id} value={b.hf_id}>{b.hf_id} (~{b.vram_gb} GB)</option>)}
            </select>
          </Field>
          <Field label="Epochs"><input type="number" min={1} max={10} value={trainForm.epochs} onChange={(e) => setTrainForm({ ...trainForm, epochs: +e.target.value })} /></Field>
          <Field label="Learning rate"><input type="number" step={0.00005} value={trainForm.learning_rate} onChange={(e) => setTrainForm({ ...trainForm, learning_rate: +e.target.value })} /></Field>
          <Field label="LoRA rank"><input type="number" value={trainForm.lora_r} onChange={(e) => setTrainForm({ ...trainForm, lora_r: +e.target.value })} /></Field>
          <Field label="Max steps" hint="-1 = full epochs"><input type="number" value={trainForm.max_steps} onChange={(e) => setTrainForm({ ...trainForm, max_steps: +e.target.value })} /></Field>
          <button className="primary" disabled={!trainForm.dataset || !canTrain}
            onClick={() => act(() => api("/training/runs", { method: "POST", json: { dataset: trainForm.dataset, config: { ...trainForm, lora_alpha: trainForm.lora_r * 2, dataset: undefined } } }))}>
            Start training</button>
        </div>
        <div className="runs">
          {(runs || []).map((r) => (
            <button key={r.run_id} className={`run-tab ${selected === r.run_id ? "active" : ""}`} onClick={() => setSelected(r.run_id)}>
              {r.run_id} <Badge tone={statusTone(r.status)}>{r.status}</Badge>
            </button>
          ))}
        </div>
        {selected && <RunDetail runId={selected} datasets={datasets || []} onAction={act} />}
      </section>
    </div>
  );
}

function RunDetail({ runId, datasets, onAction }: { runId: string; datasets: DatasetInfo[]; onAction: (fn: () => Promise<any>) => void }) {
  const { data: run } = usePoll<Run>(`/training/runs/${runId}`, 3000);
  const { data: models } = usePoll<{ models: { name: string; embedding: boolean }[] }>("/models", 20000);
  const [tag, setTag] = useState("");
  const [evalModels, setEvalModels] = useState<string[]>([]);
  const [showLog, setShowLog] = useState(false);
  if (!run) return null;
  const metrics = run.metrics || [];
  const last = [...metrics].reverse().find((m) => m.loss !== undefined);
  const step = metrics.length ? metrics[metrics.length - 1].step : 0;
  const active = ["starting", "loading", "training"].includes(run.status);
  const dsName = run.dataset_dir?.split(/[\\/]/).pop() || "";
  const defaultTag = `knowbot-${run.config?.base_model?.toLowerCase().includes("3b") ? "qwen3b" : "qwen1.5b"}:${runId.slice(4, 12)}`;
  const exported = run.export?.ollama_tag;
  const latestEval = run.evals?.[run.evals.length - 1];

  return (
    <div className="run-detail">
      <div className="grid four">
        <div className="kv"><span>Status</span><b><Badge tone={statusTone(run.status)}>{run.status}</Badge></b></div>
        <div className="kv"><span>Step</span><b>{step}{run.total_steps ? ` / ${run.total_steps}` : ""}</b></div>
        <div className="kv"><span>Train loss</span><b>{last?.loss?.toFixed(4) ?? "—"}</b></div>
        <div className="kv"><span>Eval loss</span><b>{(run.final_eval_loss ?? [...metrics].reverse().find((m) => m.eval_loss !== undefined)?.eval_loss)?.toFixed(4) ?? "—"}</b></div>
        <div className="kv"><span>Base</span><b className="small">{run.config?.base_model}</b></div>
        <div className="kv"><span>Examples</span><b>{run.dataset ? `${run.dataset.train_examples} train / ${run.dataset.val_examples} val` : "—"}</b></div>
        <div className="kv"><span>GPU</span><b className="small">{run.gpu?.name ?? "—"} {run.peak_gpu_mem_gb ? `· peak ${run.peak_gpu_mem_gb} GB` : ""}</b></div>
        <div className="kv"><span>Time</span><b>{run.train_seconds ? `${Math.round(run.train_seconds / 60)} min` : "—"}</b></div>
      </div>
      {active && run.total_steps && <Progress value={step / run.total_steps} />}
      {run.error && <div className="notice warn">{run.error}</div>}
      <LossChart metrics={metrics} />
      <div className="row gap wrap">
        {active && <button className="danger" onClick={() => onAction(() => api(`/training/runs/${runId}/stop`, { method: "POST" }))}>Stop</button>}
        {!active && !run.has_adapter && run.has_checkpoints && <button onClick={() => onAction(() => api(`/training/runs/${runId}/resume`, { method: "POST" }))}>Resume from last checkpoint</button>}
        <button className="link" onClick={() => setShowLog(!showLog)}>{showLog ? "Hide log" : "Show log"}</button>
      </div>
      {showLog && <pre className="log">{run.log_tail || "(empty)"}</pre>}

      {run.has_adapter && (
        <div className="grid two">
          <div className="sub">
            <h4>3 · Export to Ollama</h4>
            <p className="muted small">Zips the LoRA adapter, merges it into the base model, converts to GGUF (q8_0) with llama.cpp, and runs <code>ollama create</code>.</p>
            {exported ? (
              <div className="row gap wrap">
                <Badge tone="good">In Ollama as {exported}</Badge>
                <button onClick={() => onAction(() => api("/models/default", { method: "POST", json: { model: exported } }))}>Use as default chat model</button>
                <a href={`/api/training/runs/${runId}/adapter.zip`}>Download LoRA adapter (.zip)</a>
              </div>
            ) : (
              <div className="row gap">
                <input value={tag} onChange={(e) => setTag(e.target.value)} placeholder={defaultTag} />
                <button className="primary" onClick={() => onAction(() => api(`/training/runs/${runId}/export`, { method: "POST", json: { tag: tag || defaultTag } }))}>Export</button>
              </div>
            )}
          </div>
          <div className="sub">
            <h4>4 · Evaluate on held-out questions</h4>
            <p className="muted small">Runs models through the real RAG prompt on this dataset's validation documents (never trained on).</p>
            <div className="checks">
              {(models?.models || []).filter((m) => !m.embedding).map((m) => (
                <label key={m.name} className="check small">
                  <input type="checkbox" checked={evalModels.includes(m.name)}
                    onChange={(e) => setEvalModels(e.target.checked ? [...evalModels, m.name] : evalModels.filter((x) => x !== m.name))} />{m.name}
                </label>
              ))}
            </div>
            <button disabled={!evalModels.length || !datasets.some((d) => d.name === dsName)}
              onClick={() => onAction(() => api("/training/evaluate", { method: "POST", json: { dataset: dsName, models: evalModels, run_id: runId, limit: 60 } }))}>
              Run evaluation</button>
          </div>
        </div>
      )}
      {latestEval && <EvalTable result={latestEval.results} when={latestEval.created_at} />}
    </div>
  );
}

function EvalTable({ result, when }: { result: EvalResult; when: string }) {
  const pct = (v: number | null) => (v === null ? "—" : `${Math.round(v * 100)}%`);
  const [open, setOpen] = useState<string | null>(null);
  return (
    <div className="sub">
      <h4>Evaluation <span className="muted small">({new Date(when).toLocaleString()})</span></h4>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Model</th><th title="Answerable questions where the model cited any source">Cites</th>
            <th title="Cited the source that actually holds the answer">Right source</th><th title="Token F1 vs reference answer">Answer F1</th>
            <th title="Refused although the answer was in the sources (lower is better)">False refusals</th>
            <th title="Correctly refused when the answer was NOT in the sources">Refusal acc.</th>
            <th title="Share of 5-word phrases copied verbatim from the sources (lower = answers in its own words)">Copied</th>
            <th title="Share of answer sentences the verifier confirms against the sources (higher = no made-up facts)">Faithful</th>
            <th>Avg words</th><th>Avg s</th><th /></tr></thead>
          <tbody>
            {Object.entries(result).map(([m, r]) => (
              <tr key={m}>
                <td>{m}<div className="muted small">n={r.n}</div></td>
                <td>{pct(r.citation_rate)}</td><td>{pct(r.correct_source_rate)}</td><td>{r.answer_f1.toFixed(2)}</td>
                <td>{pct(r.false_refusal_rate)}</td><td>{pct(r.refusal_accuracy)}</td>
                <td>{r.copy_rate === undefined ? "—" : pct(r.copy_rate)}</td><td>{r.faithfulness === undefined ? "—" : pct(r.faithfulness)}</td><td>{r.avg_words}</td><td>{r.avg_seconds}</td>
                <td><button className="link" onClick={() => setOpen(open === m ? null : m)}>{open === m ? "Hide" : "Samples"}</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {open && result[open].samples.map((s, i) => (
        <div key={i} className="sample">
          <Badge>{s.kind}</Badge> <b>{s.question}</b>
          <div className="small"><span className="muted">Reference:</span> {s.reference}</div>
          <div className="small"><span className="muted">Model:</span> {s.output}</div>
        </div>
      ))}
    </div>
  );
}

function LossChart({ metrics }: { metrics: Metric[] }) {
  const train = metrics.filter((m) => m.loss !== undefined);
  const evals = metrics.filter((m) => m.eval_loss !== undefined);
  if (train.length < 2) return <p className="muted small">Loss chart appears after the first logged steps.</p>;
  const W = 640, H = 200, P = 36;
  const maxStep = Math.max(...metrics.map((m) => m.step));
  const vals = [...train.map((m) => m.loss!), ...evals.map((m) => m.eval_loss!)];
  const hi = Math.max(...vals), lo = Math.min(0, ...vals);
  const x = (s: number) => P + ((W - 2 * P) * s) / Math.max(1, maxStep);
  const y = (v: number) => H - P + 8 - ((H - 2 * P) * (v - lo)) / Math.max(1e-9, hi - lo);
  const line = (pts: [number, number][]) => pts.map(([a, b], i) => `${i ? "L" : "M"}${x(a).toFixed(1)},${y(b).toFixed(1)}`).join(" ");
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Training and validation loss by step">
        <line x1={P} y1={H - P + 8} x2={W - P} y2={H - P + 8} className="axis" />
        <line x1={P} y1={P - 8} x2={P} y2={H - P + 8} className="axis" />
        <text x={P - 6} y={y(hi) + 4} className="tick" textAnchor="end">{hi.toFixed(2)}</text>
        <text x={P - 6} y={y(lo) + 4} className="tick" textAnchor="end">{lo.toFixed(1)}</text>
        <text x={W - P} y={H - 6} className="tick" textAnchor="end">step {maxStep}</text>
        <path d={line(train.map((m) => [m.step, m.loss!]))} className="series-a" />
        {evals.length > 0 && <path d={line(evals.map((m) => [m.step, m.eval_loss!]))} className="series-b" />}
        {evals.map((m) => <circle key={m.step} cx={x(m.step)} cy={y(m.eval_loss!)} r={3} className="dot-b" />)}
      </svg>
      <figcaption className="legend small"><span className="key a" />train loss <span className="key b" />validation loss</figcaption>
    </figure>
  );
}
