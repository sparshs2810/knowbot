import { useEffect, useRef, useState } from "react";
import { api, Citation, Message, usePoll } from "../api";
import { Badge, Markdown } from "../components";

type ChatRow = { id: number; title: string; model?: string; updated_at: string };
type Attachment = { source_id: number; name: string; state: "reading" | "ready" | "failed"; note?: string };
const ATTACH_ACCEPT = ".pdf,.png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp,.docx,.txt,.md";
type ModelRow = { name: string; embedding: boolean; fine_tuned: boolean; parameter_size?: string };

const FLAG_TEXT: Record<string, string> = {
  no_sources: "No matching sources in your knowledge base, so no answer was generated. You can ask me to search the web for it.",
  no_web_results: "The web search found nothing readable for this, so no answer was generated.",
  web_search: "Answered from a live web search (pages read now, not saved to your knowledge base).",
  uncited_answer: "The model answered without citing sources. Treat it as unverified.",
  invalid_citation_removed: "Removed citation numbers that did not match any source.",
  revised_after_verification: "The first draft had claims the sources did not support; it was revised.",
  unsupported_claims: "Some statements could still not be verified against the sources (listed below).",
  not_verified: "The fact-check could not run on this answer, so it is unchecked. Treat it with care.",
  general_knowledge_unverified: "Not from your knowledge base: general model knowledge, unverified.",
  error: "Something went wrong generating this answer.",
};

export default function Chat() {
  const { data: chats, reload: reloadChats } = usePoll<ChatRow[]>("/chats", 30000);
  const { data: modelData } = usePoll<{ models: ModelRow[]; default_model: string }>("/models", 30000);
  const [chatId, setChatId] = useState<number | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [model, setModel] = useState("");
  const [mode, setMode] = useState("auto");
  const [allowGeneral, setAllowGeneral] = useState(false);
  const [busy, setBusy] = useState(false);
  const [openCite, setOpenCite] = useState<{ msg: number; n: number } | null>(null);
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const [dragging, setDragging] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const reading = attachments.some((a) => a.state === "reading");

  const setAtt = (id: number, patch: Partial<Attachment>) =>
    setAttachments((as) => as.map((a) => (a.source_id === id ? { ...a, ...patch } : a)));

  const attach = async (files: FileList | File[] | null) => {
    for (const file of Array.from(files || [])) {
      const fd = new FormData();
      fd.append("file", file);
      try {
        const r = await api<{ source_id: number; name: string; job_id: number }>("/chat/attachments", { method: "POST", body: fd });
        setAttachments((as) => [...as, { source_id: r.source_id, name: r.name, state: "reading", note: "Uploading…" }]);
        // Follow the reading job (OCR for images and scanned pages) until the file can be asked about.
        for (;;) {
          await new Promise((res) => setTimeout(res, 1000));
          const j = await api<{ status: string; progress: number; message?: string; result?: any }>(`/jobs/${r.job_id}`);
          if (j.status === "running") { setAtt(r.source_id, { note: j.message || "Reading…" }); continue; }
          setAtt(r.source_id, j.status === "done" && (j.result?.added || j.result?.updated || j.result?.unchanged)
            ? { state: "ready", note: undefined }
            : { state: "failed", note: j.message || "Could not read this file" });
          break;
        }
      } catch (e) {
        setAttachments((as) => [...as, { source_id: -Date.now(), name: file.name, state: "failed", note: (e as Error).message }]);
      }
    }
  };

  const chatModels = (modelData?.models || []).filter((m) => !m.embedding);
  useEffect(() => {
    if (!model && modelData) setModel(modelData.default_model);
  }, [modelData, model]);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const openChat = async (id: number) => {
    abortRef.current?.abort();
    const d = await api<{ messages: Message[]; chat: { attachments?: { source_id: number; name: string; status: string }[] } }>(`/chats/${id}`);
    setChatId(id);
    setMessages(d.messages);
    setOpenCite(null);
    setAttachments((d.chat.attachments || []).map((a) => ({ source_id: a.source_id, name: a.name,
      state: a.status === "ok" ? "ready" : a.status === "syncing" ? "reading" : "failed" })));
  };

  const newChat = () => {
    abortRef.current?.abort();
    setChatId(null);
    setMessages([]);
    setOpenCite(null);
    setAttachments([]);
  };

  const send = async () => {
    const text = input.trim();
    if (!text || busy || reading) return;
    setInput("");
    setBusy(true);
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const ready = attachments.filter((a) => a.state === "ready");
    setMessages((m) => [...m, { role: "user", content: text },
      { role: "assistant", content: "", pending: true, status: ready.length ? "Reading the attached file(s)..." : "Searching knowledge base..." }]);
    const patch = (fn: (m: Message) => Message) =>
      setMessages((ms) => ms.map((m, i) => (i === ms.length - 1 ? fn(m) : m)));
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, chat_id: chatId, model, mode, allow_general: allowGeneral,
          attachments: ready.map((a) => a.source_id) }),
        signal: ctrl.signal,
      });
      if (!res.ok || !res.body) throw new Error((await res.json()).detail || res.statusText);
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const line of lines) {
          if (!line.trim()) continue;
          const ev = JSON.parse(line);
          if (ev.type === "chat") setChatId(ev.chat_id);
          else if (ev.type === "meta") patch((m) => ({ ...m, mode: ev.mode, model: ev.model, citations: ev.citations, status: (ev.understood_as ? `Understood as: "${ev.understood_as}". ` : "") + (ev.web ? (ev.web.error ? `Web search failed (${ev.web.error}). ` : `Read ${ev.web.pages_read} of ${ev.web.results} web results in ${ev.web.seconds}s. `) : "") + (ev.citations.length ? "Writing answer..." : "No matching sources") }));
          else if (ev.type === "token") patch((m) => ({ ...m, content: m.content + ev.text }));
          else if (ev.type === "status") patch((m) => ({ ...m, status: ev.text }));
          else if (ev.type === "replace") patch((m) => ({ ...m, content: ev.content }));
          else if (ev.type === "unsupported") patch((m) => ({ ...m, unsupported: ev.sentences }));
          else if (ev.type === "done") patch((m) => ({ ...m, content: ev.content, citations: ev.citations, flags: ev.flags, mode: ev.mode, pending: false, status: undefined }));
          else if (ev.type === "error") patch((m) => ({ ...m, content: `Error: ${ev.error}`, flags: ["error"], pending: false, status: undefined }));
        }
      }
    } catch (e) {
      if ((e as Error).name !== "AbortError") patch((m) => ({ ...m, content: `Error: ${(e as Error).message}`, flags: ["error"], pending: false, status: undefined }));
    } finally {
      setBusy(false);
      reloadChats();
    }
  };

  const remove = async (id: number) => {
    await api(`/chats/${id}`, { method: "DELETE" });
    if (id === chatId) newChat();
    reloadChats();
  };

  return (
    <div className="chat-layout">
      <aside className="history">
        <button className="primary wide" onClick={newChat}>+ New chat</button>
        <div className="history-list">
          {(chats || []).map((c) => (
            <div key={c.id} className={`history-item ${c.id === chatId ? "active" : ""}`}>
              <button className="history-title" onClick={() => openChat(c.id)} title={c.title}>{c.title}</button>
              <button className="icon" aria-label="Delete chat" onClick={() => remove(c.id)}>×</button>
            </div>
          ))}
          {chats && chats.length === 0 && <p className="muted small">No chats yet.</p>}
        </div>
      </aside>

      <section className="chat-main">
        <div className="messages">
          {messages.length === 0 && (
            <div className="empty">
              <h2>Ask your knowledge base</h2>
              <p className="muted">Answers come only from your stored sources, with numbered citations. Short by default — ask for a
                <em> summary</em> or a <em>detailed</em> answer, or pick a style below. Use 📎 (or drop a file here) to ask
                about an image or PDF: its text is read on this PC, with OCR for photos and scans.</p>
              <div className="suggestions">
                {["What did the Supreme Court decide in Miranda v. Arizona?", "Summarize the causes of World War I",
                  "Explain in detail how photosynthesis works", "Who directed Oppenheimer?"].map((s) => (
                  <button key={s} className="chip" onClick={() => setInput(s)}>{s}</button>
                ))}
              </div>
            </div>
          )}
          {messages.map((m, i) => (
            <div key={i} className={`msg ${m.role}`}>
              {m.content && !m.pending && <CopyButton text={m.content} />}
              {m.role === "user" ? (
                <div className="bubble">{m.content}</div>
              ) : (
                <div className="answer">
                  <div className="answer-meta">
                    {m.mode && <Badge tone="info">{m.mode}</Badge>}
                    {m.model && <span className="muted small">{m.model}</span>}
                    {m.status && <span className="muted small pulse">{m.status}</span>}
                  </div>
                  {m.content ? <Markdown text={m.content} onCite={(n) => setOpenCite({ msg: i, n })} /> : m.pending && <div className="typing"><span /><span /><span /></div>}
                  {(m.flags || []).filter((f) => f.startsWith("escalated_to:")).map((f) => (
                    <div key={f} className="notice">The selected model's answer failed verification, so {f.split(":").slice(1).join(":")} answered from the same sources.</div>
                  ))}
                  {(m.flags || []).filter((f) => f.startsWith("rephrased:")).map((f) => (
                    <div key={f} className="muted small">Rephrased in plain words and re-checked against the sources (text copied word for word: {f.split(":")[1]}% → {f.split(":")[2]}%).</div>
                  ))}
                  {(m.flags || []).filter((f) => FLAG_TEXT[f]).map((f) => (
                    <div key={f} className={`notice ${["unsupported_claims", "uncited_answer", "general_knowledge_unverified", "error"].includes(f) ? "warn" : ""}`}>{FLAG_TEXT[f]}</div>
                  ))}
                  {m.unsupported && m.unsupported.length > 0 && (
                    <ul className="unsupported">{m.unsupported.map((s, k) => <li key={k}>{s}</li>)}</ul>
                  )}
                  {!m.pending && m.citations && m.citations.length > 0 && (
                    <Sources cites={m.citations} open={openCite?.msg === i ? openCite.n : null} onOpen={(n) => setOpenCite(n ? { msg: i, n } : null)} />
                  )}
                </div>
              )}
            </div>
          ))}
          <div ref={endRef} />
        </div>

        <div className={`composer ${dragging ? "drag" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => { e.preventDefault(); setDragging(false); attach(e.dataTransfer.files); }}>
          {attachments.length > 0 && (
            <div className="attachments">
              {attachments.map((a) => (
                <span key={a.source_id} className={`att-chip ${a.state}`} title={a.note || a.name}>
                  {a.state === "reading" ? <span className="spinner" aria-hidden="true" /> : <span aria-hidden="true">{a.state === "ready" ? "📄" : "⚠"}</span>}
                  <span className="att-name">{a.name}</span>
                  {a.state !== "ready" && a.note && <span className="muted small">{a.note.slice(0, 60)}</span>}
                  <button className="icon" aria-label={`Remove ${a.name}`} onClick={() => setAttachments((as) => as.filter((x) => x.source_id !== a.source_id))}>×</button>
                </span>
              ))}
            </div>
          )}
          <textarea
            value={input}
            placeholder={attachments.some((a) => a.state === "ready") ? "Ask about the attached file… (Enter to send)"
              : "Ask a question… (Enter to send, Shift+Enter for a new line)"}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send();
              }
            }}
            rows={2}
          />
          <div className="composer-bar">
            <input ref={fileRef} type="file" multiple accept={ATTACH_ACCEPT} hidden
              onChange={(e) => { attach(e.target.files); e.target.value = ""; }} />
            <button className="icon-btn" aria-label="Attach images or PDFs" title="Attach images or PDFs (text is read with OCR)"
              onClick={() => fileRef.current?.click()}>📎</button>
            <select value={model} onChange={(e) => setModel(e.target.value)} aria-label="Model">
              {chatModels.map((m) => <option key={m.name} value={m.name}>{m.fine_tuned ? "★ " : ""}{m.name}</option>)}
            </select>
            <select value={mode} onChange={(e) => setMode(e.target.value)} aria-label="Answer style">
              <option value="auto">Style: auto</option>
              <option value="concise">Concise</option>
              <option value="summary">Summary</option>
              <option value="detailed">Comprehensive</option>
            </select>
            <label className="check small">
              <input type="checkbox" checked={allowGeneral} onChange={(e) => setAllowGeneral(e.target.checked)} />
              Allow unverified general knowledge when no source matches
            </label>
            <span className="spacer" />
            {busy ? <button onClick={() => abortRef.current?.abort()}>Stop</button>
              : <button className="primary" onClick={send} disabled={!input.trim() || reading} title={reading ? "Wait until the attachment is read" : undefined}>Send</button>}
          </div>
        </div>
      </section>
    </div>
  );
}

/** Copies a message; shown when the message is hovered (always visible on touch screens and when focused). */
function CopyButton({ text }: { text: string }) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  const copy = async () => {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {  // older browsers / plain-http hosts: fall back to a hidden textarea
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        const ok = document.execCommand("copy");
        document.body.removeChild(ta);
        if (!ok) throw new Error("copy failed");
      }
      setState("copied");
    } catch {
      setState("failed");
    }
    setTimeout(() => setState("idle"), 1500);
  };
  return (
    <button className={`copy-btn ${state}`} onClick={copy} aria-label="Copy message" title="Copy">
      {state === "copied" ? "✓ Copied" : state === "failed" ? "Copy failed" : "⧉ Copy"}
    </button>
  );
}

function Sources({ cites, open, onOpen }: { cites: Citation[]; open: number | null; onOpen: (n: number | null) => void }) {
  return (
    <div className="sources">
      <div className="muted small">Sources</div>
      {cites.map((c) => (
        <div key={c.n} className={`source ${open === c.n ? "open" : ""}`}>
          <button className="source-head" onClick={() => onOpen(open === c.n ? null : c.n)}>
            <span className="num">{c.n}</span>
            <span className="source-title">{c.title}</span>
            <span className="muted small">{c.source}</span>
          </button>
          {open === c.n && (
            <div className="source-body">
              <p>{c.snippet}{c.snippet.length >= 400 ? "…" : ""}</p>
              <div className="row gap small muted">
                {c.url && <a href={c.url} target="_blank" rel="noreferrer">Open source ↗</a>}
                {c.license && <span>License: {c.license}</span>}
                <span>Match {Math.round(c.similarity * 100)}%</span>
              </div>
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
