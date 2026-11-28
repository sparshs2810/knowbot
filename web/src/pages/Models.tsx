import { useState } from "react";
import { api, usePoll } from "../api";
import { Badge, JobView } from "../components";

type Installed = { name: string; size_gb: number; family?: string; parameter_size?: string; quantization?: string; loaded: boolean; embedding: boolean; fine_tuned: boolean };

export default function Models() {
  const { data: hwData, reload: reloadHw } = usePoll<any>("/hardware", 60000);
  const { data: mData, reload } = usePoll<{ models: Installed[]; default_model: string; verifier_model?: string; effective_verifier: string }>("/models", 10000);
  const [jobIds, setJobIds] = useState<number[]>([]);
  const [custom, setCustom] = useState("");
  const [error, setError] = useState<string>();
  const hw = hwData?.hardware;
  const rec = hwData?.recommendations;

  const act = async (fn: () => Promise<any>) => {
    setError(undefined);
    try {
      const r = await fn();
      if (r?.job_id) setJobIds((j) => [r.job_id, ...j]);
      reload();
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const pull = (name: string) => act(() => api("/models/pull", { method: "POST", json: { model: name } }));
  const fitTone = (f: string) => (f === "gpu" ? "good" : f === "too_large" ? "bad" : "warn") as "good" | "bad" | "warn";

  return (
    <div className="page">
      <header className="page-head"><h1>Models & hardware</h1></header>
      {error && <div className="notice warn">{error}</div>}
      {jobIds.length > 0 && <div className="card">{jobIds.slice(0, 4).map((id) => <JobView key={id} id={id} onDone={() => { reload(); reloadHw(); }} />)}</div>}

      {hw && (
        <section className="card">
          <h3>This machine</h3>
          <div className="grid four">
            <div className="kv"><span>GPU</span><b>{hw.gpus[0] ? `${hw.gpus[0].name} · ${hw.gpus[0].vram_gb} GB` : "None detected (CPU only)"}</b></div>
            <div className="kv"><span>CPU</span><b className="small">{hw.cpu} · {hw.cpu_cores}C/{hw.cpu_threads}T</b></div>
            <div className="kv"><span>RAM</span><b>{hw.ram_gb} GB ({hw.ram_available_gb} free)</b></div>
            <div className="kv"><span>Disk free</span><b>{hw.disk_free_gb} GB</b></div>
          </div>
          <p className="small">Recommended chat model: <b>{rec.best_chat_model}</b>. {rec.finetune_note}</p>
        </section>
      )}

      <section className="card">
        <h3>Recommended models</h3>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Model</th><th>Size</th><th>Fits?</th><th>Good for</th><th /></tr></thead>
            <tbody>
              {(rec?.models || []).map((m: any) => (
                <tr key={m.name}>
                  <td><b>{m.name}</b> {m.name === rec.best_chat_model && <Badge tone="info">recommended</Badge>}<div className="muted small">{m.params}</div></td>
                  <td>~{m.size_gb} GB</td>
                  <td><Badge tone={fitTone(m.fit)}>{m.fit_label}</Badge></td>
                  <td className="small">{m.use}</td>
                  <td>{m.installed ? <Badge tone="good">installed</Badge> : <button disabled={m.fit === "too_large"} onClick={() => pull(m.name)}>Download</button>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="row gap">
          <input value={custom} onChange={(e) => setCustom(e.target.value)} placeholder="Any Ollama model, e.g. mistral:7b" />
          <button disabled={!custom} onClick={() => pull(custom)}>Download</button>
        </div>
      </section>

      <section className="card">
        <h3>Answer verifier</h3>
        <p className="muted small">After each answer, a model checks every sentence against the cited sources and fixes wrong citations.
          A small model should not grade itself, so the strongest installed model is used by default.</p>
        <div className="row gap">
          <select value={mData?.verifier_model || ""} onChange={(e) => act(() => api("/models/verifier", { method: "POST", json: { model: e.target.value || null } }))}>
            <option value="">Automatic (currently {mData?.effective_verifier})</option>
            {(mData?.models || []).filter((m) => !m.embedding).map((m) => <option key={m.name} value={m.name}>{m.name}</option>)}
          </select>
        </div>
      </section>

      <section className="card">
        <h3>Installed in Ollama</h3>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Name</th><th>Params</th><th>Quant</th><th>Size</th><th /></tr></thead>
            <tbody>
              {(mData?.models || []).map((m) => (
                <tr key={m.name}>
                  <td><b>{m.name}</b>{" "}
                    {m.name === mData?.default_model && <Badge tone="info">default</Badge>}{" "}
                    {m.fine_tuned && <Badge tone="good">fine-tuned</Badge>}{" "}
                    {m.embedding && <Badge>embeddings</Badge>}{" "}
                    {m.loaded && <Badge tone="warn">in memory</Badge>}</td>
                  <td>{m.parameter_size}</td><td>{m.quantization}</td><td>{m.size_gb} GB</td>
                  <td className="actions">
                    {!m.embedding && m.name !== mData?.default_model &&
                      <button onClick={() => act(() => api("/models/default", { method: "POST", json: { model: m.name } }))}>Make default</button>}
                    <button className="danger" onClick={() => confirm(`Delete ${m.name} from Ollama? You would need to download or re-export it again.`) &&
                      act(() => api(`/models/${encodeURIComponent(m.name)}`, { method: "DELETE" }))}>Delete</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
