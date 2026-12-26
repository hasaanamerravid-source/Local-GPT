/* Local-GPT — chat controller */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const STORE = { settings: "lg.term.settings", sessions: "lg.term.sessions" };
  const COMMANDS = [
    ["/help", "list commands"],
    ["/new", "start a new chat"],
    ["/clear", "clear this chat"],
    ["/mode precise|balanced|creative", "set generation profile"],
    ["/web on|off", "toggle last-resort web lookup"],
    ["/theme dark|light", "switch color scheme"],
    ["/accent green|amber|cyan|violet", "switch accent color"],
    ["/trace on|off", "toggle reasoning trace"],
    ["/think on|off", "toggle model thinking display"],
    ["/type on|off", "toggle animated output"],
    ["/skills", "list loaded skills and plugins"],
    ["/status", "show server status and active model"],
    ["/train", "open the training report"],
    ["/export", "download this chat as a ZIP"],
    ["/settings", "open settings"],
  ];

  const defaults = {
    theme: "dark", accent: "green", trace: true, think: true, type: false,
    scan: false, web: true, mode: "balanced",
  };

  let settings = load(STORE.settings, defaults);
  let sessions = load(STORE.sessions, []);
  let active = sessions[0] || "default";
  let health = {};
  let extensions = { skills: [], plugins: [] };
  let busy = false;
  let activeController = null;
  let activeStop = null;
  let inputHistory = [];
  let histPos = -1;
  let attachments = [];
  let paletteRows = [];
  let paletteSel = 0;

  function load(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      if (raw === null) return Array.isArray(fallback) ? fallback.slice() : Object.assign({}, fallback);
      const v = JSON.parse(raw);
      if (Array.isArray(fallback)) return Array.isArray(v) ? v.slice() : fallback.slice();
      return v && typeof v === "object" && !Array.isArray(v)
        ? Object.assign({}, fallback, v) : Object.assign({}, fallback);
    } catch (_) { return Array.isArray(fallback) ? fallback.slice() : Object.assign({}, fallback); }
  }
  function save(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); } catch (_) {}
  }
  function esc(text) {
    return String(text ?? "").replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  function time() {
    return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  /* ----------------------------------------------------------- settings */
  function applySettings() {
    const root = document.documentElement;
    root.dataset.theme = settings.theme;
    root.dataset.accent = settings.accent;
    root.dataset.scan = settings.scan ? "1" : "0";
    $("btn-web").textContent = "Web: " + (settings.web ? "on" : "off");
    $("btn-web").setAttribute("aria-pressed", String(settings.web));
    $("btn-mode").textContent = settings.mode.charAt(0).toUpperCase() + settings.mode.slice(1);
    $("btn-think").textContent = "Thinking: " + (settings.think ? "on" : "off");
    $("btn-think").setAttribute("aria-pressed", String(settings.think));
    $("set-theme").value = settings.theme;
    $("set-accent").value = settings.accent;
    $("set-mode").value = settings.mode;
    $("set-trace").checked = !!settings.trace;
    $("set-think").checked = !!settings.think;
    $("set-type").checked = !!settings.type;
    $("set-scan").checked = !!settings.scan;
    $("set-web").checked = !!settings.web;
    $("session-badge").textContent = "chat: " + active;
    save(STORE.settings, settings);
  }
  function setSetting(key, value) {
    settings[key] = value;
    applySettings();
  }

  /* ------------------------------------------------------------ sessions */
  function normalizeSessions(list) {
    // Migrate old random ids ("s…") and duplicate / malformed entries to
    // stable human-readable names: CHAT 01, CHAT 02, ... in their existing order.
    const out = [];
    let n = 1;
    for (const raw of Array.isArray(list) ? list : []) {
      let name = String(raw ?? "").trim();
      if (!name) continue;
      if (!/^CHAT \d{2,}$/.test(name)) {
        while (out.includes("CHAT " + String(n).padStart(2, "0"))) n++;
        name = "CHAT " + String(n).padStart(2, "0");
      }
      if (!out.includes(name)) out.push(name);
    }
    if (!out.length) out.push("CHAT 01");
    return out;
  }
  function ensureSession(name) {
    if (!sessions.includes(name)) {
      sessions.unshift(name);
      if (sessions.length > 64) sessions.length = 64;
      save(STORE.sessions, sessions);
    }
    active = name;
    $("scrollback").innerHTML = "";
    $("banner").hidden = false;
    $("session-badge").textContent = "chat: " + active;
    renderSessions();
  }
  function renderSessions() {
    const list = $("session-list");
    list.innerHTML = "";
    for (const name of sessions) {
      const item = document.createElement("div");
      item.className = "session-item" + (name === active ? " active" : "");
      item.innerHTML = `<span class="sid">❯</span><span class="stitle">${esc(name)}</span>
        <button class="sdel" title="Delete session" aria-label="Delete ${esc(name)}">✕</button>`;
      item.addEventListener("click", (e) => {
        if (e.target.classList.contains("sdel")) {
          e.stopPropagation();
          deleteSession(name);
        } else if (name !== active) {
          sessions = sessions.filter((s) => s !== name);
          sessions.unshift(name);
          save(STORE.sessions, sessions);
          ensureSession(name);
          $("scrollback").innerHTML = "";
          showWelcome();
        }
      });
      list.appendChild(item);
    }
  }
  function deleteSession(name) {
    api("/api/reset", { session: name }, () => {});
    sessions = sessions.filter((s) => s !== name);
    save(STORE.sessions, sessions);
    if (name === active) {
      active = sessions[0] || "CHAT 01";
      ensureSession(active);
      $("scrollback").innerHTML = "";
      showWelcome();
    }
    renderSessions();
  }
  function newSession() {
    // First unused CHAT NN so deleting a middle session never produces
    // collisions or "-2" suffixes.
    let n = 1;
    while (sessions.includes("CHAT " + String(n).padStart(2, "0"))) n++;
    const name = "CHAT " + String(n).padStart(2, "0");
    sessions.unshift(name);
    if (sessions.length > 64) sessions.length = 64;
    save(STORE.sessions, sessions);
    api("/api/reset", { session: name }, () => {});
    ensureSession(name);
    $("scrollback").innerHTML = "";
    showWelcome();
    $("input").focus();
  }
  function showWelcome() {
    $("banner").hidden = false;
    addSystem([
      ["Local-GPT", "ready — ask me anything"],
      ["Stack", health.layers || "code · brain · retrieval · model"],
      ["Web", settings.web ? "lookups enabled as a last resort" : "offline only"],
    ]);
  }

  /* --------------------------------------------------------------- API */
  async function api(path, payload, onDone, files, signal) {
    try {
      let opts;
      if (files && files.length) {
        const form = new FormData();
        for (const [k, v] of Object.entries(payload)) form.append(k, String(v ?? ""));
        for (const f of files) form.append("files", f, f.name);
        opts = { method: "POST", body: form };
      } else {
        opts = {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        };
      }
      if (signal) opts.signal = signal;
      const res = await fetch(path, opts);
      const data = await res.json().catch(() => ({}));
      onDone(data, res.ok);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      onDone({ reply: "connection lost: " + err.message, source: "error", thinking: [] }, false);
    }
  }
  async function streamChat(payload, signal, onChunk, onFinal) {
    // POST /api/stream returns newline-delimited JSON: chunk events while the
    // model writes, then one final event with the verified reply + trace.
    try {
      const res = await fetch("/api/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal,
      });
      if (!res.ok || !res.body) {
        const data = await res.json().catch(() => ({}));
        onFinal(data, false);
        return;
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "", final = null;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, nl).trim();
          buffer = buffer.slice(nl + 1);
          if (!line) continue;
          let ev;
          try { ev = JSON.parse(line); } catch (_) { continue; }
          if (ev.type === "chunk") onChunk(ev.text || "");
          else if (ev.type === "final") final = ev;
        }
      }
      if (final) onFinal(final, final.source !== "error");
      else onFinal({ reply: "(no reply)", source: "error", thinking: [] }, false);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      onFinal({ reply: "connection lost: " + err.message, source: "error", thinking: [] }, false);
    }
  }
  async function pollHealth() {
    try {
      const res = await fetch("/api/health");
      health = await res.json();
      if (!health._webSynced && typeof health.web === "boolean") {
        settings.web = health.web;
        health._webSynced = true;
        applySettings();
      }
      $("led").classList.remove("off");
      $("health-state").textContent = "ONLINE";
      $("health-model").textContent = health.model || "—";
      $("health-layers").textContent = health.layers || "—";
      $("set-model").textContent = "Model: " + (health.model || "—");
      $("set-extensions").textContent = "Skills: " + (health.skills || 0) +
        " · Plugins: " + (health.plugins || 0);
      $("banner-meta").textContent = (health.model || "local model") +
        " · " + (health.skills || 0) + " skills · " + (health.plugins || 0) +
        " plugins · from scratch";
      if (!extensions._loaded) refreshExtensions();
    } catch (_) {
      $("led").classList.add("off");
      $("health-state").textContent = "OFFLINE";
    }
  }
  async function pollTrain() {
    try {
      const res = await fetch("/api/train");
      const d = await res.json();
      if (!d || !d.total) return;
      $("train-state").textContent = d.pct >= 100 ? "done" : "running";
      $("train-bar").style.width = Math.min(100, d.pct || 0) + "%";
      $("train-step").textContent = "step " + (d.step || 0) + "/" + d.total;
      $("train-eta").textContent = d.eta ? "eta " + d.eta : "";
      $("train-loss").textContent = d.loss != null ? "loss " + Number(d.loss).toFixed(3) : "loss —";
    } catch (_) {}
  }
  async function refreshExtensions() {
    try {
      extensions = await (await fetch("/api/extensions")).json();
      extensions._loaded = true;
    } catch (_) {}
  }

  /* -------------------------------------------------------- markdown */
  const KEYWORDS = /\b(def|class|return|import|from|as|if|elif|else|for|while|in|not|and|or|try|except|finally|with|yield|lambda|async|await|const|let|var|function|export|default|new|public|private|static|void|int|float|str|bool|None|True|False|true|false|null|SELECT|FROM|WHERE|JOIN|GROUP|ORDER|BY|INSERT|UPDATE|DELETE|CREATE|TABLE)\b/g;

  function highlight(code) {
    // Tokenise on comments, strings, numbers, keywords; escape each piece once.
    const pattern = /("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|#[^\n]*|\/\/[^\n]*|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
    let out = "", last = 0, m;
    while ((m = pattern.exec(code)) !== null) {
      out += esc(code.slice(last, m.index));
      const tok = m[0];
      let cls = "";
      if (tok.startsWith("#") || tok.startsWith("//")) cls = "tok-cmt";
      else if (/^["'`]/.test(tok)) cls = "tok-str";
      else if (/^\d/.test(tok)) cls = "tok-num";
      else if (/^(def|class|return|import|from|as|if|elif|else|for|while|in|not|and|or|try|except|finally|with|yield|lambda|async|await|const|let|var|function|export|default|new|public|private|static|void|int|float|str|bool|None|True|False|true|false|null|SELECT|FROM|WHERE|JOIN|GROUP|ORDER|BY|INSERT|UPDATE|DELETE|CREATE|TABLE)$/.test(tok)) cls = "tok-kw";
      out += cls ? `<span class="${cls}">${esc(tok)}</span>` : esc(tok);
      last = pattern.lastIndex;
    }
    out += esc(code.slice(last));
    return out;
  }

  function markdown(text) {
    const blocks = [];
    let s = String(text || "");
    // Fenced code blocks first, so their contents are never parsed as markdown.
    s = s.replace(/```([A-Za-z0-9_+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const id = blocks.length;
      blocks.push(`<div class="codeblock"><div class="code-head"><span>${esc(lang || "code")}</span>
        <span class="code-act"><button data-act="wrap" title="Toggle wrapping">wrap</button>
        <button data-act="copy" title="Copy code">copy</button></span></div>
        <pre><code>${highlight(code.replace(/\n$/, ""))}</code></pre></div>`);
      return `\u0000CODE${id}\u0000`;
    });
    s = esc(s);
    // Inline formatting
    s = s.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    // Italic only when the asterisks hug non-space text, so "15 * 0.01 * 240"
    // keeps its multiplication signs instead of turning into emphasis.
    s = s.replace(/(^|[^\w*])\*([^\s*][^*\n]*?[^\s*]|\S)\*(?![\w*])/g, "$1<em>$2</em>");
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    // Tables
    s = s.replace(/(?:^\|.+\|\n)+/gm, (block) => {
      const rows = block.trim().split("\n").filter(Boolean);
      if (rows.length < 2 || !/^\|[\s:|-]+\|$/.test(rows[1])) return block;
      const cells = (row) => row.slice(1, -1).split("|").map((c) => c.trim());
      if (!/^[\s:|-]+$/.test(rows[1].slice(1, -1).replace(/\|/g, ""))) return block;
      const head = cells(rows[0]).map((c) => `<th>${c}</th>`).join("");
      const body = rows.slice(2).map((r) => "<tr>" + cells(r).map((c) => `<td>${c}</td>`).join("") + "</tr>").join("");
      return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>\n`;
    });
    const lines = s.split("\n");
    let html = "", list = null;
    const closeList = () => { if (list) { html += `</${list}>`; list = null; } };
    for (const line of lines) {
      const t = line.trim();
      if (/^#{1,3}\s/.test(t)) { closeList(); html += `<h${t.match(/^#+/)[0].length}>${t.replace(/^#+\s*/, "")}</h${t.match(/^#+/)[0].length}>\n`; }
      else if (/^[-*_]{3,}$/.test(t)) { closeList(); html += "<hr>\n"; }
      else if (/^>\s?/.test(t)) { closeList(); html += `<blockquote>${t.replace(/^>\s?/, "")}</blockquote>\n`; }
      else if (/^[-*]\s/.test(t)) { if (list !== "ul") { closeList(); html += "<ul>"; list = "ul"; } html += `<li>${t.slice(2)}</li>`; }
      else if (/^\d+\.\s/.test(t)) { if (list !== "ol") { closeList(); html += "<ol>"; list = "ol"; } html += `<li>${t.replace(/^\d+\.\s/, "")}</li>`; }
      else if (!t) { closeList(); }
      else { closeList(); html += `<p>${t}</p>\n`; }
    }
    closeList();
    return html.replace(/\u0000CODE(\d+)\u0000/g, (_, i) => blocks[+i]);
  }

  /* ----------------------------------------------------------- entries */
  function scroll() {
    const box = $("scrollback");
    box.scrollTop = box.scrollHeight;
  }
  function addSystem(pairs) {
    const e = document.createElement("div");
    e.className = "entry entry-bot";
    const rows = pairs.map(([k, v]) => `<div><span class="badge alt">${esc(k)}</span> ${esc(v)}</div>`).join("");
    e.innerHTML = `<span class="bot-glyph">::</span><div class="content">${rows}</div>`;
    $("scrollback").appendChild(e);
    scroll();
  }
  function addUser(text) {
    $("banner").hidden = true;
    const e = document.createElement("div");
    e.className = "entry entry-user";
    const chips = attachments.map((f) => `<span class="attach-chip">⤒ ${esc(f.name)}</span>`).join("");
    e.innerHTML = `<span class="sigil">❯</span><div class="body">${chips}${esc(text)}</div>`;
    $("scrollback").appendChild(e);
    scroll();
  }
  function prettySource(source) {
    const s = String(source || "reply");
    if (s === "no-match") return "no local match";
    if (s === "no-match (web)") return "no local match · web";
    return s;
  }
  function addBot(reply, source, thinking, animate) {
    $("banner").hidden = true;
    const e = document.createElement("div");
    e.className = "entry entry-bot";
    const isErr = source === "error" || String(source).startsWith("safety");
    const badge = `<span class="badge ${isErr ? "err" : ""}">${esc(prettySource(source))}</span>`;
    const trace = settings.trace && thinking && thinking.length
      ? `<details class="trace" open><summary>Reasoning trace (${thinking.length})</summary><ul>${thinking.map((t) => `<li>${esc(t)}</li>`).join("")}</ul></details>`
      : "";
    e.innerHTML = `<span class="bot-glyph">◆</span><div class="content">
      <div class="entry-meta">${badge}<span class="entry-time">${time()}</span>
        <span class="entry-actions"><button data-act="copy">copy</button><button data-act="redo">redo</button></span>
      </div>${trace}<div class="think-slot"></div><div class="md"></div></div>`;
    $("scrollback").appendChild(e);
    const slot = e.querySelector(".think-slot");
    const body = e.querySelector(".md");
    const closeRe = /<\/think(?:\s*>|(?=[,.;:!?\s]|$))/;
    const renderText = (text) => {
      const raw = String(text);
      const open = raw.indexOf("<think>");
      if (open >= 0) {
        const rest = raw.slice(open + 7);
        const hit = rest.match(closeRe);
        const thought = hit ? rest.slice(0, hit.index) : rest;
        const tail = hit ? rest.slice(hit.index).replace(/^<\/think(?:\s*>|[,.;:!?\s]*)/, "") : "";
        slot.innerHTML = (settings.trace && settings.think)
          ? `<details class="trace think" open><summary>Model thinking${hit ? "" : " (incomplete)"}</summary><div class="think-body">${esc(thought.trim())}</div></details>`
          : "";
        return markdown((raw.slice(0, open) + " " + tail).trim());
      }
      slot.innerHTML = "";
      return markdown(raw);
    };
    if (animate && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      let i = 0;
      const step = () => {
        i = Math.min(reply.length, i + 9);
        body.innerHTML = renderText(reply.slice(0, i));
        scroll();
        if (i < reply.length) setTimeout(step, 14);
      };
      step();
    } else {
      body.innerHTML = renderText(reply);
    }
    scroll();
    return e;
  }
  function renderStreaming(pending, text) {
    const slot = pending.querySelector(".think-slot");
    const body = pending.querySelector(".md");
    if (!slot || !body) return;
    const raw = String(text || "");
    const closeRe = /<\/think(?:\s*>|(?=[,.;:!?\s]|$))/;
    const open = raw.indexOf("<think>");
    if (open >= 0) {
      const rest = raw.slice(open + 7);
      const hit = rest.match(closeRe);
      const thought = hit ? rest.slice(0, hit.index) : rest;
      const tail = hit ? rest.slice(hit.index).replace(/^<\/think(?:\s*>|[,.;:!?\s]*)/, "") : "";
      slot.innerHTML = (settings.trace && settings.think)
        ? `<details class="trace think" open><summary>Model thinking${hit ? "" : " (streaming…)"}</summary><div class="think-body">${esc(thought.trim())}</div></details>`
        : "";
      body.innerHTML = markdown(hit ? (raw.slice(0, open) + " " + tail).trim() : raw.slice(0, open).trim());
      return;
    }
    slot.innerHTML = "";
    body.innerHTML = markdown(raw);
  }
  $("scrollback").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-act]");
    if (!btn) return;
    const act = btn.dataset.act;
    if (act === "copy") {
      const code = btn.closest(".codeblock");
      const text = (code ? code.querySelector("pre") : btn.closest(".entry").querySelector(".md")).innerText;
      navigator.clipboard?.writeText(text).catch(() => {});
      const old = btn.textContent;
      btn.textContent = "copied";
      setTimeout(() => { btn.textContent = old; }, 900);
    } else if (act === "wrap") {
      btn.closest(".codeblock").classList.toggle("wrap");
    } else if (act === "redo") {
      const entry = btn.closest(".entry").previousElementSibling;
      if (entry) send(entry.querySelector(".body").innerText);
    }
  });

  /* ---------------------------------------------------------- commands */
  function send(raw) {
    const text = String(raw || "").trim();
    if (!text && !attachments.length) return;
    if (busy) return;
    if (text && !text.startsWith("/")) {
      inputHistory.push(text);
      if (inputHistory.length > 100) inputHistory.shift();
      histPos = -1;
    }
    addUser(text || "read the attached files");
    const files = attachments.slice();
    attachments = [];
    renderAttachments();

    if (text.startsWith("/")) { runCommand(text); return; }
    busy = true;
    $("btn-send").disabled = false;
    $("btn-send").textContent = "Stop";
    const pending = addBot("", "working…", [], false);
    pending.classList.add("cursor-blink");
    let stopped = false;
    const controller = new AbortController();
    const finishTurn = () => {
      busy = false;
      activeController = null;
      activeStop = null;
      $("btn-send").disabled = false;
      $("btn-send").textContent = "Send";
    };
    activeController = controller;
    activeStop = () => {
      if (stopped) return;
      stopped = true;
      controller.abort();
      fetch("/api/stop", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session: active }),
      }).catch(() => {});
      pending.remove();
      finishTurn();
      addBot("Stopped — generation cancelled.", "stopped", [], false);
      $("input").focus();
    };
    if (files.length) {
      api("/api/chat", {
        message: text, session: active, web: settings.web, mode: settings.mode,
      }, (data, ok) => {
        if (stopped) return;
        pending.remove();
        finishTurn();
        addBot(data.reply || "(no reply)", ok ? (data.source || "reply") : "error",
               data.thinking || [], settings.type);
        pollHealth();
      }, files, controller.signal);
      return;
    }
    streamChat({
      message: text, session: active, web: settings.web, mode: settings.mode,
    }, controller.signal, (chunk) => {
      if (stopped) return;
      pending.classList.remove("cursor-blink");
      pending.querySelector(".entry-meta .badge").textContent = "streaming…";
      renderStreaming(pending, chunk);
      scroll();
    }, (data, ok) => {
      if (stopped) return;
      pending.remove();
      finishTurn();
      addBot(data.reply || "(no reply)", ok ? (data.source || "reply") : "error",
             data.thinking || [], settings.type);
      pollHealth();
    });
  }

  function runCommand(line) {
    const [cmd, ...rest] = line.slice(1).trim().split(/\s+/);
    const arg = rest.join(" ").trim().toLowerCase();
    const info = (text) => addBot(text, "system", [], false);
    switch ((cmd || "").toLowerCase()) {
      case "help":
        info(COMMANDS.map(([c, d]) => `- \`${c}\` — ${d}`).join("\n") +
             "\n\nPlain messages go through: code library → brain → retrieval → model → web.");
        break;
      case "new": newSession(); info("Started session `" + active + "`."); break;
      case "clear":
        api("/api/reset", { session: active }, () => {});
        $("scrollback").innerHTML = "";
        showWelcome();
        break;
      case "mode":
        if (["precise", "balanced", "creative"].includes(arg)) {
          setSetting("mode", arg); info("Mode set to `" + arg + "`.");
        } else info("Usage: `/mode precise|balanced|creative` (current: " + settings.mode + ")");
        break;
      case "web":
        if (["on", "off", "true", "false"].includes(arg)) {
          setSetting("web", ["on", "true"].includes(arg));
          info("Web lookups " + (settings.web ? "enabled" : "disabled") + ".");
        } else info("Usage: `/web on|off` (current: " + (settings.web ? "on" : "off") + ")");
        break;
      case "theme":
        if (["dark", "light"].includes(arg)) { setSetting("theme", arg); info("Theme: " + arg); }
        else info("Usage: `/theme dark|light`");
        break;
      case "accent":
        if (["green", "amber", "cyan", "violet"].includes(arg)) { setSetting("accent", arg); info("Accent: " + arg); }
        else info("Usage: `/accent green|amber|cyan|violet`");
        break;
      case "trace": case "think": case "type": case "scan":
        if (["on", "off", "true", "false"].includes(arg)) {
          setSetting(cmd, ["on", "true"].includes(arg)); info(cmd + " " + (settings[cmd] ? "on" : "off"));
        } else info("Usage: `/" + cmd + " on|off`");
        break;
      case "skills":
        info("**Skills:** " + ((extensions.skills || []).map((s) => s.name || s.id).join(", ") || "none") +
             "\n\n**Plugins:** " + ((extensions.plugins || []).map((p) => p.name).join(", ") || "none"));
        break;
      case "status":
        pollHealth();
        info("Model: `" + (health.model || "—") + "`\nStack: " + (health.layers || "—") +
             "\nMode: `" + settings.mode + "` · Web: " + (settings.web ? "on" : "off") +
             "\nSession: `" + active + "`");
        break;
      case "train": window.open("/progress", "_blank", "noopener"); info("Opened training report."); break;
      case "export": exportSession(); break;
      case "settings": openSettings(); break;
      default: info("Unknown command `/" + esc(cmd) + "`. Type `/help` for the list.");
    }
  }

  function exportSession() {
    window.location.href = "/api/export?session=" + encodeURIComponent(active) + "&format=zip";
  }

  /* --------------------------------------------------------- attachments */
  function renderAttachments() {
    const row = $("attach-row");
    row.innerHTML = "";
    row.hidden = attachments.length === 0;
    for (let i = 0; i < attachments.length; i++) {
      const f = attachments[i];
      const chip = document.createElement("span");
      chip.className = "attach-chip";
      chip.innerHTML = `⤒ ${esc(f.name)} <button title="Remove">✕</button>`;
      chip.querySelector("button").addEventListener("click", () => {
        attachments.splice(i, 1);
        renderAttachments();
      });
      row.appendChild(chip);
    }
  }
  function pickFiles(list) {
    for (const f of Array.from(list || [])) {
      if (f.size > 4 * 1024 * 1024) continue;
      attachments.push(f);
      if (attachments.length >= 5) break;
    }
    renderAttachments();
  }

  /* ----------------------------------------------------- palette/modal */
  function openPalette() {
    $("palette-overlay").hidden = false;
    $("palette-input").value = "";
    renderPalette("");
    $("palette-input").focus();
  }
  function closeOverlays() {
    $("palette-overlay").hidden = true;
    $("settings-overlay").hidden = true;
    $("input").focus();
  }
  function renderPalette(query) {
    const q = query.trim().toLowerCase();
    const rows = COMMANDS.map(([c, d]) => ({ label: c, desc: d, run: () => send(c) }));
    for (const s of sessions) rows.push({ label: "session: " + s, desc: "switch session", run: () => {
      sessions = sessions.filter((x) => x !== s);
      sessions.unshift(s);
      save(STORE.sessions, sessions);
      ensureSession(s);
      $("scrollback").innerHTML = "";
      showWelcome();
      if (window.innerWidth <= 860) $("sidebar").classList.add("collapsed");
    }});
    paletteRows = rows.filter((r) => !q || (r.label + r.desc).toLowerCase().includes(q));
    paletteSel = 0;
    drawPalette();
  }
  function drawPalette() {
    const list = $("palette-list");
    list.innerHTML = "";
    paletteRows.forEach((r, i) => {
      const el = document.createElement("button");
      el.className = "palette-row" + (i === paletteSel ? " sel" : "");
      el.innerHTML = `<span class="p-cmd">${esc(r.label)}</span><span class="p-desc">${esc(r.desc)}</span>`;
      el.addEventListener("click", () => { closeOverlays(); r.run(); });
      list.appendChild(el);
    });
  }
  function openSettings() {
    refreshExtensions().then(() => pollHealth());
    $("settings-overlay").hidden = false;
  }

  /* ------------------------------------------------------------- wiring */
  function bind() {
    $("btn-send").addEventListener("click", () => {
      if (busy) { if (activeStop) activeStop(); return; }
      send($("input").value);
      $("input").value = "";
      resize();
    });
    $("input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        send($("input").value);
        $("input").value = "";
        resize();
      } else if (e.key === "ArrowUp" && !$("input").value) {
        if (inputHistory.length) {
          histPos = histPos < 0 ? inputHistory.length - 1 : Math.max(0, histPos - 1);
          $("input").value = inputHistory[histPos];
          resize();
        }
      } else if (e.key === "ArrowDown" && histPos >= 0) {
        histPos++;
        $("input").value = histPos >= inputHistory.length ? "" : inputHistory[histPos];
        resize();
      }
    });
    $("input").addEventListener("input", resize);
    $("btn-new").addEventListener("click", newSession);
    $("btn-web").addEventListener("click", () => setSetting("web", !settings.web));
    $("btn-mode").addEventListener("click", () => {
      const modes = ["precise", "balanced", "creative"];
      setSetting("mode", modes[(modes.indexOf(settings.mode) + 1) % modes.length]);
    });
    $("btn-think").addEventListener("click", () => setSetting("think", !settings.think));
    $("btn-sidebar").addEventListener("click", () => $("sidebar").classList.toggle("collapsed"));
    $("btn-palette").addEventListener("click", openPalette);
    $("btn-settings").addEventListener("click", openSettings);
    $("btn-settings-close").addEventListener("click", closeOverlays);
    $("btn-attach").addEventListener("click", () => $("file-input").click());
    $("file-input").addEventListener("change", (e) => { pickFiles(e.target.files); e.target.value = ""; });
    $("btn-export").addEventListener("click", exportSession);
    $("btn-wipe").addEventListener("click", () => {
      if (!confirm("Delete all local conversations and settings?")) return;
      localStorage.removeItem(STORE.settings);
      localStorage.removeItem(STORE.sessions);
      settings = Object.assign({}, defaults);
      sessions = ["CHAT 01"];
      applySettings();
      api("/api/reset", { session: active }, () => {});
      ensureSession("CHAT 01");
      $("scrollback").innerHTML = "";
      showWelcome();
      closeOverlays();
    });
    for (const [id, key] of [["set-theme", "theme"], ["set-accent", "accent"], ["set-mode", "mode"]]) {
      $(id).addEventListener("change", (e) => setSetting(key, e.target.value));
    }
    for (const [id, key] of [["set-trace", "trace"], ["set-think", "think"],
                             ["set-type", "type"], ["set-scan", "scan"],
                             ["set-web", "web"]]) {
      $(id).addEventListener("change", (e) => setSetting(key, e.target.checked));
    }
    $("palette-input").addEventListener("input", (e) => renderPalette(e.target.value));
    $("palette-input").addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        paletteSel = Math.max(0, Math.min(paletteRows.length - 1,
          paletteSel + (e.key === "ArrowDown" ? 1 : -1)));
        drawPalette();
      } else if (e.key === "Enter" && paletteRows[paletteSel]) {
        const run = paletteRows[paletteSel].run;
        closeOverlays();
        run();
      }
    });
    document.addEventListener("keydown", (e) => {
      const mod = e.ctrlKey || e.metaKey;
      if (e.key === "Escape") { closeOverlays(); return; }
      if (mod && e.key.toLowerCase() === "k") { e.preventDefault(); openPalette(); }
      else if (mod && e.key === ",") { e.preventDefault(); openSettings(); }
      else if (mod && e.key.toLowerCase() === "b") { e.preventDefault(); $("sidebar").classList.toggle("collapsed"); }
      else if (mod && e.key.toLowerCase() === "l") { e.preventDefault(); $("scrollback").innerHTML = ""; showWelcome(); }
    });
    $("composer").addEventListener("dragover", (e) => { e.preventDefault(); $("composer").style.borderTopColor = "var(--accent)"; });
    $("composer").addEventListener("dragleave", () => { $("composer").style.borderTopColor = ""; });
    $("composer").addEventListener("drop", (e) => {
      e.preventDefault(); $("composer").style.borderTopColor = "";
      pickFiles(e.dataTransfer.files);
    });
  }
  function resize() {
    const el = $("input");
    el.style.height = "auto";
    el.style.height = Math.min(190, el.scrollHeight) + "px";
  }

  applySettings();
  if (window.innerWidth <= 860) $("sidebar").classList.add("collapsed");
  sessions = normalizeSessions(sessions);
  if (!sessions.includes(active)) active = sessions[0];
  save(STORE.sessions, sessions);
  ensureSession(active);
  showWelcome();
  bind();
  pollHealth();
  pollTrain();
  setInterval(pollHealth, 15000);
  setInterval(pollTrain, 10000);
  $("input").focus();
})();
