import { useEffect, useState } from "react";
import { formatEta, Job, usePoll } from "./api";
import Chat from "./pages/Chat";
import Knowledge from "./pages/Knowledge";
import Models from "./pages/Models";
import Training from "./pages/Training";

const TABS = [
  { id: "chat", label: "Chat" },
  { id: "knowledge", label: "Knowledge" },
  { id: "training", label: "Training" },
  { id: "models", label: "Models" },
] as const;
type Tab = (typeof TABS)[number]["id"];

export default function App() {
  const [tab, setTab] = useState<Tab>(() => (location.hash.slice(1) as Tab) || "chat");
  const { data: status, error } = usePoll<any>("/status", 10000);
  const { data: running } = usePoll<Job[]>("/jobs?status=running&limit=20", 5000);
  const sync = (running || [])[0];
  useEffect(() => {
    const onHash = () => {
      const t = location.hash.slice(1) as Tab;
      if (TABS.some((x) => x.id === t)) setTab(t);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const go = (t: Tab) => {
    setTab(t);
    history.replaceState(null, "", `#${t}`);
  };
  return (
    <div className="app">
      <nav className="topbar">
        <div className="brand">KnowBot</div>
        <div className="tabs" role="tablist">
          {TABS.map((t) => (
            <button key={t.id} role="tab" aria-selected={tab === t.id} className={tab === t.id ? "active" : ""} onClick={() => go(t.id)}>{t.label}</button>
          ))}
        </div>
        {sync && (
          <button className="sync-badge small" onClick={() => go(sync.kind === "dataset" || sync.kind === "export" || sync.kind === "eval" ? "training" : sync.kind === "pull" ? "models" : "knowledge")}
            title={`${sync.title}\n${sync.message || ""}`}>
            <span className="spinner" aria-hidden="true" />
            {sync.kind === "sync" ? "Syncing" : sync.title.split(" ")[0]} {(sync.progress * 100).toFixed(0)}% · {formatEta(sync.eta_seconds).replace("about ", "")}
            {(running || []).length > 1 && ` (+${(running || []).length - 1})`}
          </button>
        )}
        <div className="health small">
          {error ? <span className="dot bad" /> : status?.ollama_ok ? <span className="dot good" /> : <span className="dot bad" />}
          {error ? "API offline" : status?.ollama_ok ? `Ollama ${status.ollama} · ${status.knowledge.documents} docs` : "Ollama not running"}
        </div>
      </nav>
      {status && !status.embed_model_installed && (
        <div className="notice warn banner">Embedding model <code>{status.embed_model}</code> is not installed. Run <code>ollama pull {status.embed_model}</code>.</div>
      )}
      <main className={tab === "chat" ? "main chat" : "main"}>
        {tab === "chat" && <Chat />}
        {tab === "knowledge" && <Knowledge status={status} />}
        {tab === "training" && <Training />}
        {tab === "models" && <Models />}
      </main>
    </div>
  );
}
