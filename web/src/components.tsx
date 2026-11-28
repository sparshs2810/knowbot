import { Fragment, ReactNode, useEffect, useRef, useState } from "react";
import { api, formatEta, Job, usePoll } from "./api";

export function Progress({ value }: { value: number }) {
  return (
    <div className="progress" role="progressbar" aria-valuenow={Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100}>
      <div style={{ width: `${Math.max(2, Math.min(100, value * 100))}%` }} />
    </div>
  );
}

export function Badge({ tone = "neutral", children }: { tone?: "neutral" | "good" | "warn" | "bad" | "info"; children: ReactNode }) {
  return <span className={`badge ${tone}`}>{children}</span>;
}

export function statusTone(s?: string): "neutral" | "good" | "warn" | "bad" | "info" {
  if (!s) return "neutral";
  if (["done", "ok", "finished"].includes(s)) return "good";
  if (["failed", "error"].includes(s)) return "bad";
  if (["running", "syncing", "training", "loading", "starting"].includes(s)) return "info";
  if (["cancelled", "stopped"].includes(s)) return "warn";
  return "neutral";
}

/** Live view of one background job; calls onDone once when it finishes. */
export function JobView({ id, onDone, onlyFinished }: { id: number; onDone?: (j: Job) => void; onlyFinished?: boolean }) {
  const notified = useRef(false);
  const [showLog, setShowLog] = useState(false);
  const { data: job } = usePoll<Job>(`/jobs/${id}`, 1500, (j) => !j || j.status === "running");
  useEffect(() => {
    if (job && job.status !== "running" && !notified.current) {
      notified.current = true;
      onDone?.(job);
    }
  }, [job, onDone]);
  if (!job || (onlyFinished && job.status === "running")) return null;
  return (
    <div className="job">
      <div className="row between">
        <strong>{job.title}</strong>
        <span className="row gap">
          <Badge tone={statusTone(job.status)}>{job.status}</Badge>
          {job.status === "running" && (
            <button className="link" onClick={() => api(`/jobs/${id}/cancel`, { method: "POST" })}>Cancel</button>
          )}
          {job.log_tail && <button className="link" onClick={() => setShowLog(!showLog)}>{showLog ? "Hide log" : "Log"}</button>}
        </span>
      </div>
      {job.status === "running" && <Progress value={job.progress} />}
      {job.message && <div className="row between muted small"><span>{job.message}</span>
        {job.status === "running" && <span>{(job.progress * 100).toFixed(1)}% · {formatEta(job.eta_seconds)}</span>}</div>}
      {showLog && <pre className="log">{job.log_tail}</pre>}
    </div>
  );
}

/** Every running background job (syncs, downloads, dataset generation, export), live from the server. */
export function ActiveJobs({ kinds, onChange }: { kinds?: string[]; onChange?: () => void }) {
  const { data } = usePoll<Job[]>("/jobs?status=running&limit=20", 3000);
  const jobs = (data || []).filter((j) => !kinds || kinds.includes(j.kind));
  const count = useRef(0);
  useEffect(() => {
    if (jobs.length !== count.current) {
      count.current = jobs.length;
      onChange?.();
    }
  }, [jobs.length, onChange]);
  if (!jobs.length) return null;
  return (
    <section className="card active-jobs" aria-live="polite">
      <h3>Running now</h3>
      {jobs.map((j) => (
        <div key={j.id} className="job">
          <div className="row between">
            <strong>{j.title}</strong>
            <span className="row gap">
              <b className="pct">{(j.progress * 100).toFixed(1)}%</b>
              <button className="link" onClick={() => api(`/jobs/${j.id}/cancel`, { method: "POST" })}>Stop</button>
            </span>
          </div>
          <Progress value={j.progress} />
          <div className="row between small muted">
            <span>{j.message}</span>
            <span>{formatEta(j.eta_seconds)}</span>
          </div>
        </div>
      ))}
      <p className="muted small">Syncs run on the server and continue if you close this page. Bulk syncs resume by themselves after a restart.</p>
    </section>
  );
}

/** Tiny, safe markdown: headings, bullets, numbered lists, bold, and [n] citation markers. */
export function Markdown({ text, onCite }: { text: string; onCite?: (n: number) => void }) {
  const inline = (s: string, key: string) => {
    const parts = s.split(/(\*\*[^*]+\*\*|\[\d{1,2}\])/g);
    return parts.map((p, i) => {
      if (/^\*\*[^*]+\*\*$/.test(p)) return <strong key={`${key}-${i}`}>{p.slice(2, -2)}</strong>;
      const m = p.match(/^\[(\d{1,2})\]$/);
      if (m) return <sup key={`${key}-${i}`}><button className="cite" onClick={() => onCite?.(Number(m[1]))}>{m[1]}</button></sup>;
      return <Fragment key={`${key}-${i}`}>{p}</Fragment>;
    });
  };
  const blocks: ReactNode[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flush = () => {
    if (!list) return;
    const items = list.items.map((it, i) => <li key={i}>{inline(it, `li${blocks.length}-${i}`)}</li>);
    blocks.push(list.ordered ? <ol key={blocks.length}>{items}</ol> : <ul key={blocks.length}>{items}</ul>);
    list = null;
  };
  text.split("\n").forEach((raw) => {
    const line = raw.trim();
    const bullet = line.match(/^[-*•]\s+(.*)/);
    const num = line.match(/^\d+[.)]\s+(.*)/);
    if (bullet || num) {
      const ordered = !!num;
      if (!list || list.ordered !== ordered) {
        flush();
        list = { ordered, items: [] };
      }
      list.items.push((bullet || num)![1]);
      return;
    }
    flush();
    if (!line) return;
    const h = line.match(/^#{1,6}\s+(.*)/);
    if (h) blocks.push(<h4 key={blocks.length}>{inline(h[1], `h${blocks.length}`)}</h4>);
    else blocks.push(<p key={blocks.length}>{inline(line, `p${blocks.length}`)}</p>);
  });
  flush();
  return <div className="md">{blocks}</div>;
}

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
      {hint && <small className="muted">{hint}</small>}
    </label>
  );
}
