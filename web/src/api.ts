import { useEffect, useRef, useState } from "react";

export async function api<T = any>(path: string, opts: RequestInit & { json?: unknown } = {}): Promise<T> {
  const { json, ...rest } = opts;
  const res = await fetch(`/api${path}`, {
    ...rest,
    headers: json !== undefined ? { "Content-Type": "application/json", ...(rest.headers || {}) } : rest.headers,
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  });
  if (!res.ok) {
    let msg = res.statusText;
    try {
      msg = (await res.json()).detail ?? msg;
    } catch {
      /* not json */
    }
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return res.json();
}

/** Polls `path` every `ms` while `active` (or always when active is undefined). */
export function usePoll<T>(path: string | null, ms = 3000, active?: (v: T | undefined) => boolean) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState<string>();
  const activeRef = useRef(active);
  activeRef.current = active;
  const tick = useRef(0);
  const [version, setVersion] = useState(0);
  useEffect(() => {
    if (!path) return;
    let stop = false;
    let timer: number | undefined;
    const my = ++tick.current;
    const load = async () => {
      try {
        const v = await api<T>(path);
        if (stop || my !== tick.current) return;
        setData(v);
        setError(undefined);
        if (!activeRef.current || activeRef.current(v)) timer = window.setTimeout(load, ms);
      } catch (e) {
        if (!stop) {
          setError(String((e as Error).message));
          timer = window.setTimeout(load, ms * 2);
        }
      }
    };
    load();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [path, ms, version]);
  return { data, error, reload: () => setVersion((v) => v + 1) };
}

export type Job = {
  id: number; kind: string; title: string; status: string; progress: number; message?: string; result?: any; log_tail?: string;
  eta_seconds?: number | null;
};

export function formatEta(s?: number | null): string {
  if (s === null || s === undefined || !isFinite(s)) return "estimating time left…";
  if (s < 90) return "about a minute left";
  const m = Math.round(s / 60);
  return m < 60 ? `about ${m} min left` : `about ${Math.floor(m / 60)} h ${m % 60} min left`;
}

export type Citation = {
  n: number; title: string; url?: string; snippet: string; similarity: number; source?: string; kind?: string; license?: string;
};

export type Message = {
  id?: number; role: "user" | "assistant"; content: string; mode?: string; model?: string;
  citations?: Citation[]; flags?: string[]; status?: string; unsupported?: string[]; pending?: boolean;
};
