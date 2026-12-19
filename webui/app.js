/* ==========================================================================
   local-gpt — interface controller
   Wires the offline chatbot API (/api/chat, /api/health, /api/train) to the
   page: conversations, markdown + highlighted code, a reasoning timeline, a
   full settings view (theme, accent, density, behaviour), a command palette
   and the live training widget. No external dependencies.
   ========================================================================== */
(function () {
  "use strict";

  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var uid = function () { return Math.random().toString(36).slice(2) + Date.now().toString(36); };

  var store = {
    get: function (k, f) { try { var v = localStorage.getItem(k); return v === null ? f : JSON.parse(v); } catch (e) { return f; } },
    set: function (k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} },
    raw: function (k, f) { try { var v = localStorage.getItem(k); return v === null ? f : v; } catch (e) { return f; } },
    setRaw: function (k, v) { try { localStorage.setItem(k, v); } catch (e) {} },
    del: function (k) { try { localStorage.removeItem(k); } catch (e) {} }
  };

  var darkMedia = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

  /* ----------------------------------------------------------- settings -- */
  var DEFAULTS = {
    theme: "system", accent: "auto", web: "1", reasoning: "1",
    mode: "balanced", stream: "1", sendEnter: "1", autoScroll: "1",
    codeWrap: "0", density: "comfortable", timestamps: "1", motion: "1",
    bg: "medium", size: "medium"
  };
  var KEYS = {
    theme: "lg_theme_v2", accent: "lg_accent_v2", web: "lg_web_v2",
    reasoning: "lg_reasoning_v2", mode: "lg_mode_v2", stream: "lg_stream_v2",
    sendEnter: "lg_sendenter_v2", autoScroll: "lg_autoscroll_v2",
    codeWrap: "lg_codewrap_v2", density: "lg_density_v2",
    timestamps: "lg_timestamps_v2", motion: "lg_motion_v2",
    bg: "lg_bg_v2", size: "lg_size_v2"
  };
  var MODE_ORDER = ["precise", "balanced", "creative"];
  var MODE_LABEL = { precise: "Precise", balanced: "Balanced", creative: "Creative" };
  var DENSITIES = ["comfortable", "compact"];
  var BGS = ["off", "subtle", "medium", "vivid"];
  var SIZES = ["small", "medium", "large"];

  var ACCENTS = {
    auto:       { name: "Auto",       light: ["#6d28d9", "#9b6bf5", "rgba(109,40,217,.12)", "rgba(109,40,217,.30)"], dark: ["#f08a3c", "#f7b06a", "rgba(240,138,60,.16)", "rgba(240,138,60,.32)"] },
    terracotta: { name: "Terracotta", light: ["#c15f3c", "#e79b72", "rgba(193,95,60,.12)", "rgba(193,95,60,.30)"], dark: ["#e0825d", "#f0a880", "rgba(224,130,93,.16)", "rgba(224,130,93,.32)"] },
    indigo:     { name: "Indigo",     light: ["#4f5bd5", "#7c86ee", "rgba(79,91,213,.12)", "rgba(79,91,213,.30)"], dark: ["#8b93f0", "#a6acef", "rgba(139,147,240,.16)", "rgba(139,147,240,.34)"] },
    emerald:    { name: "Emerald",    light: ["#0f8a63", "#3fbb91", "rgba(15,138,99,.12)", "rgba(15,138,99,.30)"], dark: ["#34c493", "#6fd3b0", "rgba(52,196,147,.16)", "rgba(52,196,147,.34)"] },
    violet:     { name: "Violet",     light: ["#7c3aed", "#a678f5", "rgba(124,58,237,.12)", "rgba(124,58,237,.30)"], dark: ["#a78bfa", "#c4b0fb", "rgba(167,139,250,.16)", "rgba(167,139,250,.34)"] }
  };

  var SET = {};
  Object.keys(KEYS).forEach(function (k) { SET[k] = store.raw(KEYS[k], DEFAULTS[k]); });
  if (["system", "light", "dark"].indexOf(SET.theme) < 0) SET.theme = "system";
  if (!ACCENTS[SET.accent]) SET.accent = "auto";
  if (MODE_ORDER.indexOf(SET.mode) < 0) SET.mode = "balanced";
  if (DENSITIES.indexOf(SET.density) < 0) SET.density = "comfortable";
  if (BGS.indexOf(SET.bg) < 0) SET.bg = "medium";
  if (SIZES.indexOf(SET.size) < 0) SET.size = "medium";

  var on = function (k) { return SET[k] === "1"; };
  function setSetting(k, v) { SET[k] = v; store.setRaw(KEYS[k], v); }
  function setBool(k, v) { setSetting(k, v ? "1" : "0"); }

  /* Fail loudly but never freeze: surface uncaught UI errors (e.g. a missing
     DOM node) as a toast instead of silently breaking the page. */
  var _lastUiError = 0;
  window.addEventListener("error", function (e) {
    var now = Date.now();
    if (now - _lastUiError < 4000) return;
    _lastUiError = now;
    try { toast("UI hiccup: " + (e.message || "unexpected error").slice(0, 90), "#i-info"); } catch (_) {}
  });

  /* ------------------------------------------------------------ refs -- */
  var app = $("#app");
  var backdrop = $("#backdrop");
  var mainEl = $("#main");
  var thread = $("#thread");
  var stream = $("#stream");
  var box = $("#messageInput");
  var form = $("#composer");
  var sendBtn = $("#sendBtn");
  var attachBtn = $("#attachBtn");
  var attachInput = $("#fileInput");
  var attachList = $("#attachmentsList");
  var convsEl = $("#conversationsList");
  var titleEl = $("#title");
  var subEl = $("#subtitle");
  var scrollBtn = $("#scrollBtn");
  var searchIn = $("#searchInput");
  var searchClr = $("#searchClear");
  var onlineDot = $("#onlineDot");
  var statusTxt = $("#statusText");
  var trainingWidget = $("#trainingWidget");
  var trainingPct = $("#trainingPct");
  var trainingFill = $("#trainingFill");
  var trainingSub = $("#trainingSub");
  var palettePanel = $("#palettePanel");
  var paletteScrim = $("#paletteScrim");
  var paletteIn = $("#paletteInput");
  var paletteResults = $("#paletteResults");
  var toastsEl = $("#toasts");
  var settingsView = $("#settingsView");
  var setNav = $("#setNav");
  var webToggle = $("#webToggle");
  var webSwitch = $("#webSwitch");
  var webDesc = $("#webDesc");
  var reasonToggle = $("#reasonToggle");
  var reasonSwitch = $("#reasonSwitch");
  var streamSwitch = $("#streamSwitch");
  var sendEnterSwitch = $("#sendEnterSwitch");
  var autoScrollSwitch = $("#autoScrollSwitch");
  var codeWrapSwitch = $("#codeWrapSwitch");
  var timestampsSwitch = $("#timestampsSwitch");
  var motionSwitch = $("#motionSwitch");
  var accentSwatches = $("#accentSwatches");
  var aboutLayers = $("#aboutLayers");
  var exportDesc = $("#exportDesc");
  var exportZipBtn = $("#exportZipBtn");
  var modeChip = $("#modeChip");
  var modeChipText = $("#modeChipText");
  var webChip = $("#webChip");
  var webChipText = $("#webChipText");
  var reasonBtn = $("#reasonBtn");
  var webBtn = $("#webBtn");
  var skillsList = $("#skillsList");
  var pluginsList = $("#pluginsList");
  var composerHints = $("#composerHints");

  /* ---------------------------------------------------------------- state -- */
  var convos = store.get("lg_convos_v2", []);
  if (!Array.isArray(convos)) convos = [];
  convos = convos.filter(function (c) { return c && c.msgs && c.msgs.length; });
  var current = null;
  var busy = false;
  var searchTerm = "";
  var webAvailable = false;
  var attachments = [];   // {file, name, size} picked for the next message
  var inflight = null;    // AbortController for the request in flight

  var _saveWarned = false;
  function save() {
    try {
      localStorage.setItem("lg_convos_v2", JSON.stringify(convos));
      _saveWarned = false;
      return true;
    } catch (e) {
      // Quota exceeded (or storage disabled): say so once instead of losing
      // conversations silently.
      if (!_saveWarned) { _saveWarned = true; toast("Could not save: browser storage is full", "#i-trash"); }
      return false;
    }
  }
  function reduceMotion() {
    return on("motion") === false || !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }

  /* -------------------------------------------------------------- markdown -- */
  function escHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function inline(s) {
    var h = escHtml(s);
    h = h.replace(/`([^`]+)`/g, "<code>$1</code>");
    h = h.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    h = h.replace(/(^|[^*\w])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    h = h.replace(/~~([^~]+)~~/g, "<s>$1</s>");
    h = h.replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    // A bare URL becomes a link too (but not the URL inside the markdown link
    // just produced: that one is preceded by a quote, not whitespace).
    h = h.replace(/(^|\s)(https?:\/\/[^\s<)"']+?)([.,;:!?]?)(?=\s|$)/g,
      function (_, before, url, tail) {
        return before + '<a href="' + url + '" target="_blank" rel="noopener noreferrer">' + url + "</a>" + tail;
      });
    return h;
  }

  var HL_KW = {
    python: "def class return if elif else for while import from as with try except finally raise pass break continue in is not and or None True False lambda yield global nonlocal assert del async await match case",
    javascript: "function return if else for while var let const import from export default class new this try catch finally throw async await yield typeof instanceof in of null undefined true false do switch case break continue delete void",
    typescript: "function return if else for while var let const import from export default class new this try catch finally throw async await yield typeof instanceof in of null undefined true false interface type enum public private readonly implements extends",
    java: "public private protected class interface extends implements static final void int long double float boolean char String if else for while do switch case break continue return new this super try catch finally throw throws import package null true false abstract enum",
    cpp: "int long double float char bool void class struct public private protected const static return if else for while do switch case break continue new delete try catch throw using namespace std vector string auto nullptr true false template typename include",
    bash: "if then else elif fi for while do done case esac function echo return export local in read exit sudo set",
    sql: "select from where group by order having join inner left right outer on insert into values update set delete create table primary key foreign references not null and or as distinct limit offset union all index",
    default: ""
  };
  var HL_COMMENT = { python: "#", bash: "#", javascript: "//", java: "//", cpp: "//", sql: "--", css: "" };
  var LANG_LABEL = { py: "Python", python: "Python", js: "JavaScript", javascript: "JavaScript", ts: "TypeScript", typescript: "TypeScript", html: "HTML", css: "CSS", bash: "Bash", sh: "Shell", shell: "Shell", sql: "SQL", json: "JSON", java: "Java", cpp: "C++", "c++": "C++", text: "Text", "": "Text" };
  var _kwCache = {};
  function kwSet(lang) {
    if (_kwCache[lang]) return _kwCache[lang];
    var s = {};
    (HL_KW[lang] || HL_KW.default).split(" ").forEach(function (w) { if (w) s[w] = 1; });
    _kwCache[lang] = s; return s;
  }
  function escRe(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }
  function highlight(raw, lang) {
    var l = String(lang || "").toLowerCase();
    if (/c\+\+/.test(l)) l = "cpp";
    var kw = kwSet(l), lc = HL_COMMENT[l] || "";
    var str = "&quot;[^\\n]*?&quot;|'[^'\\n]*'|`[^`]*`";
    var block = "\\/\\*[\\s\\S]*?\\*\\/";
    var com = lc ? escRe(lc) + "[^\\n]*" : "";
    var num = "\\b\\d+(?:\\.\\d+)?\\b";
    var word = "\\b[A-Za-z_][A-Za-z0-9_]*\\b";
    var alt = [str, block, com, num, word].filter(Boolean).join("|");
    return escHtml(raw).replace(new RegExp("(?:" + alt + ")", "g"), function (m) {
      if (m.charAt(0) === "&" || m.charAt(0) === "'" || m.charAt(0) === "`") return '<span class="tok-str">' + m + "</span>";
      if (m.indexOf("/*") === 0 || (lc && m.indexOf(lc) === 0)) return '<span class="tok-com">' + m + "</span>";
      if (m.charCodeAt(0) >= 48 && m.charCodeAt(0) <= 57) return '<span class="tok-num">' + m + "</span>";
      if (kw[m]) return '<span class="tok-kw">' + m + "</span>";
      return m;
    });
  }
  function codeBlock(code, lang) {
    var label = LANG_LABEL[String(lang || "").toLowerCase()] || (lang || "Text");
    return '<div class="code-wrap"><div class="code-head"><span class="code-lang">' + escHtml(label) +
      '</span><span class="code-tools">' +
      '<button class="wrap-btn" type="button" title="Toggle line wrapping"><svg><use href="#i-ruler"/></svg><span>Wrap</span></button>' +
      '<button class="copy-btn" type="button" data-copy><svg><use href="#i-copy"/></svg><span>Copy</span></button>' +
      '</span></div><pre><code>' + highlight(code, lang) + "</code></pre></div>";
  }
  function splitRow(s) { return s.replace(/^\s*\|/, "").replace(/\|\s*$/, "").split("|").map(function (x) { return x.trim(); }); }
  function markdown(src) {
    var lines = String(src == null ? "" : src).replace(/\r\n?/g, "\n").split("\n");
    var out = [], list = null, i = 0;
    function closeList() { if (list) { out.push("</" + list + ">"); list = null; } }
    while (i < lines.length) {
      var line = lines[i];
      var fence = line.match(/^\s*```(\S*)\s*$/);
      if (fence) {
        closeList(); var body = []; i++;
        while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) { body.push(lines[i]); i++; }
        i++; out.push(codeBlock(body.join("\n"), fence[1])); continue;
      }
      if (/^\s*$/.test(line)) { closeList(); i++; continue; }
      if (/^\s*(?:---|\*\*\*|___)\s*$/.test(line)) { closeList(); out.push("<hr>"); i++; continue; }

      /* blockquote */
      if (/^\s*>\s?/.test(line)) {
        closeList(); var q = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) { q.push(lines[i].replace(/^\s*>\s?/, "")); i++; }
        out.push("<blockquote>" + inline(q.join("\n")).replace(/\n/g, "<br>") + "</blockquote>"); continue;
      }

      /* table */
      if (line.indexOf("|") >= 0 && i + 1 < lines.length && /^\s*\|?[\s:|-]+\|?\s*$/.test(lines[i + 1]) && /-/.test(lines[i + 1])) {
        closeList();
        var header = splitRow(line); i += 2; var rows = [];
        while (i < lines.length && lines[i].indexOf("|") >= 0 && !/^\s*$/.test(lines[i])) { rows.push(splitRow(lines[i])); i++; }
        var html = "<table><thead><tr>" + header.map(function (c) { return "<th>" + inline(c) + "</th>"; }).join("") + "</tr></thead><tbody>";
        rows.forEach(function (r) {
          html += "<tr>" + header.map(function (_, k) { return "<td>" + inline(r[k] || "") + "</td>"; }).join("") + "</tr>";
        });
        out.push(html + "</tbody></table>"); continue;
      }

      var ul = line.match(/^\s*[-*+]\s+(.*)$/);
      var ol = line.match(/^\s*\d+[.)]\s+(.*)$/);
      if (ul) {
        if (list !== "ul") { closeList(); out.push("<ul>"); list = "ul"; }
        var item = ul[1], task = item.match(/^\[( |x|X)\]\s+(.*)$/);
        if (task) out.push('<li class="task"><input type="checkbox" disabled' + (task[1].toLowerCase() === "x" ? " checked" : "") + ">" + inline(task[2]) + "</li>");
        else out.push("<li>" + inline(item) + "</li>");
        i++; continue;
      }
      if (ol) { if (list !== "ol") { closeList(); out.push("<ol>"); list = "ol"; } out.push("<li>" + inline(ol[1]) + "</li>"); i++; continue; }
      var hd = line.match(/^(#{1,6})\s+(.*)$/);
      if (hd) { closeList(); var n = hd[1].length; out.push("<h" + n + ">" + inline(hd[2]) + "</h" + n + ">"); i++; continue; }
      var para = [line]; i++;
      while (i < lines.length && !/^\s*$/.test(lines[i]) && !/^\s*```/.test(lines[i]) && !/^\s*[-*+]\s+/.test(lines[i]) &&
             !/^\s*\d+[.)]\s+/.test(lines[i]) && !/^#{1,4}\s/.test(lines[i]) && !/^\s*>\s?/.test(lines[i]) &&
             !/^\s*(?:---|\*\*\*|___)\s*$/.test(lines[i]) && lines[i].indexOf("|") < 0) {
        para.push(lines[i]); i++;
      }
      out.push("<p>" + inline(para.join("\n")).replace(/\n/g, "<br>") + "</p>");
    }
    closeList();
    return out.join("");
  }

  function decorateSources(root) {
    Array.prototype.forEach.call(root.querySelectorAll ? root.querySelectorAll("p") : [], function (p) {
      if (!/^\s*sources?\s*:?\s*$/i.test(p.textContent || "")) return;
      var list = p.nextElementSibling;
      if (!list || list.tagName !== "UL") return;
      var wrap = document.createElement("div"); wrap.className = "sources";
      var label = document.createElement("span"); label.className = "sources-label";
      label.innerHTML = '<svg><use href="#i-globe"/></svg>Sources';
      var chips = document.createElement("span"); chips.className = "source-chips";
      Array.prototype.forEach.call(list.querySelectorAll("a"), function (a) {
        var chip = document.createElement("a"); chip.className = "source-chip";
        chip.href = a.getAttribute("href") || "#"; chip.target = "_blank"; chip.rel = "noopener noreferrer";
        var host = ""; try { host = new URL(chip.href).hostname.replace(/^www\./, ""); } catch (e) {}
        var t = document.createElement("span"); t.className = "sc-title"; t.textContent = a.textContent || host; chip.appendChild(t);
        if (host) { var h = document.createElement("span"); h.className = "sc-host"; h.textContent = host; chip.appendChild(h); }
        chips.appendChild(chip);
      });
      wrap.appendChild(label); wrap.appendChild(chips);
      p.parentNode.replaceChild(wrap, p);
      list.parentNode.removeChild(list);
    });
  }

  function sourceKind(src) {
    var s = String(src || "").toLowerCase();
    if (!s) return "brain";
    if (s.indexOf("error") >= 0) return "error";
    if (s.indexOf("no-match") >= 0 || s.indexOf("no answer") >= 0) return "muted";
    if (s.indexOf("skill") >= 0) return "skill";
    if (s.indexOf("plugin") >= 0) return "plugin";
    if (s.indexOf("web") >= 0) return "web";
    if (s.indexOf("code") >= 0) return "code";
    if (s.indexOf("math") >= 0 || s.indexOf("calc") >= 0) return "math";
    if (s.indexOf("retriev") >= 0 || s.indexOf("science") >= 0 || s.indexOf("phrase") >= 0) return "retrieval";
    if (s.indexOf("model") >= 0 || s.indexOf("gpt") >= 0 || s.indexOf("language") >= 0 || s.indexOf("llm") >= 0 || s.indexOf("generated") >= 0) return "model";
    return "brain";
  }

  function sourceLabel(src) {
    var s = String(src || "");
    var m = s.match(/^web\s*\(([^)]+)\)/);
    if (m) return "web · " + m[1];
    if (/^no-match/.test(s)) return "no answer";
    if (/^retrieval\s*\(/.test(s)) return "retrieval";
    var pl = s.match(/^brain\/plugin:([^/]+)/);
    if (pl) return "plugin · " + pl[1];
    if (/^brain\/skill/.test(s)) return "skill";
    if (/^brain\/plugin/.test(s)) return "plugin";
    if (/^brain\//.test(s)) return "brain · " + s.split("/")[1];
    return s || "model";
  }

  function fmtTime(ts) { if (!ts) return ""; try { return new Date(ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }); } catch (e) { return ""; } }
  function fmtInt(n) { return (n || 0).toLocaleString(); }
  function timeSpan(ts) { var t = document.createElement("span"); t.className = "t"; t.textContent = fmtTime(ts); return t; }
  function iconBtn(cls, icon, title) {
    var b = document.createElement("button"); b.type = "button"; b.className = "act-btn " + cls; b.title = title;
    b.innerHTML = '<svg><use href="#' + icon + '"/></svg>'; return b;
  }

  /* -------------------------------------------------------------- rendering -- */
  function typewrite(el, text, done) {
    var t = String(text == null ? "" : text);
    var finished = false;
    function complete() {
      if (finished) return; finished = true;
      el.innerHTML = markdown(t); decorateSources(el);
      if (done) done();
    }
    if (!on("stream") || reduceMotion() || !t) { complete(); return; }
    var caret = document.createElement("span"); caret.className = "caret";
    el.textContent = ""; el.appendChild(caret);
    var total = t.length, dur = Math.min(1100, Math.max(280, total * 4.5)), start = Date.now();
    // Timers (not rAF) so the reply always resolves, even in a background tab.
    var timer = setInterval(function () {
      if (finished) { clearInterval(timer); return; }
      var p = Math.min(1, (Date.now() - start) / dur);
      var n = Math.max(1, Math.floor(total * p));
      el.textContent = t.slice(0, n); el.appendChild(caret);
      scrollDown(false);
      if (p >= 1) { clearInterval(timer); complete(); }
    }, 16);
    setTimeout(function () { clearInterval(timer); complete(); }, dur + 600);
  }

  function reasoningEl(steps) {
    var d = document.createElement("details"); d.className = "reasoning";
    if (!on("reasoning")) d.style.display = "none";
    d.innerHTML = '<summary><svg><use href="#i-brain"/></svg><span class="r-text">Reasoning</span>' +
      '<span class="r-count">' + steps.length + '</span><span class="r-chev"><svg><use href="#i-chevron"/></svg></span></summary>' +
      '<div class="timeline"></div>';
    var tl = $(".timeline", d);
    steps.forEach(function (step, i) {
      var st = document.createElement("div"); st.className = "step";
      st.style.animationDelay = (i * 55) + "ms"; st.textContent = step; tl.appendChild(st);
    });
    return d;
  }

  function rateButtons(m) {
    var frag = document.createDocumentFragment();
    [["up", 1, "Good answer"], ["down", -1, "Bad answer"]].forEach(function (spec) {
      var b = iconBtn("act-" + spec[0], "i-thumb-" + spec[0], spec[2]);
      if (m.rating === spec[1]) b.classList.add("on");
      b.addEventListener("click", function () {
        m.rating = (m.rating === spec[1]) ? 0 : spec[1];
        var row = b.closest(".msg");
        var up = row && row.querySelector(".act-up"), dn = row && row.querySelector(".act-down");
        if (up) up.classList.toggle("on", m.rating === 1);
        if (dn) dn.classList.toggle("on", m.rating === -1);
        save();
        toast(m.rating === 1 ? "Marked as helpful" : m.rating === -1 ? "Marked as not helpful" : "Feedback cleared",
          m.rating === 1 ? "#i-thumb-up" : m.rating === -1 ? "#i-thumb-down" : "#i-check");
      });
      frag.appendChild(b);
    });
    return frag;
  }

  function messageEl(m, animate, idx) {
    var row = document.createElement("div");
    row.className = "msg " + (m.role === "user" ? "user" : "bot");
    if (typeof idx === "number") row.setAttribute("data-idx", String(idx));

    if (m.role === "user") {
      var ub = document.createElement("div"); ub.className = "bubble"; ub.textContent = m.text; row.appendChild(ub);
      if (m.attachments && m.attachments.length) {
        var ab = document.createElement("div"); ab.className = "att-list";
        var label = document.createElement("div"); label.className = "att-label"; label.textContent = "Attached";
        var chips = document.createElement("div"); chips.className = "att-chips";
        m.attachments.forEach(function (a) {
          var c = document.createElement("div"); c.className = "attachment-chip";
          c.innerHTML = '<span class="att-name">' + escHtml(a.name) + '</span>' +
            '<span class="att-size">' + formatSize(a.size) + '</span>';
          chips.appendChild(c);
        });
        ab.appendChild(label); ab.appendChild(chips); row.appendChild(ab);
      }
      var um = document.createElement("div"); um.className = "meta";
      if (on("timestamps")) um.appendChild(timeSpan(m.ts));
      um.appendChild(iconBtn("copy-msg", "i-copy", "Copy"));
      um.appendChild(iconBtn("edit-msg", "i-pencil", "Edit and resend"));
      um.appendChild(iconBtn("del-msg", "i-trash", "Delete from here"));
      row.appendChild(um);
      return row;
    }

    var head = document.createElement("div"); head.className = "bot-head";
    head.innerHTML = '<span class="model-avatar"><svg viewBox="0 0 24 24"><use href="#i-mark"/></svg></span>' +
      '<span class="model-name">local-gpt</span>';
    if (m.source) {
      var badge = document.createElement("span"); badge.className = "badge";
      badge.setAttribute("data-kind", sourceKind(m.source)); badge.textContent = sourceLabel(m.source);
      head.appendChild(badge);
    }
    if (on("timestamps")) head.appendChild(timeSpan(m.ts));
    row.appendChild(head);

    if (m.thinking && m.thinking.length) row.appendChild(reasoningEl(m.thinking));

    var answer = document.createElement("div"); answer.className = "answer"; row.appendChild(answer);

    var actions = document.createElement("div"); actions.className = "actions";
    actions.appendChild(iconBtn("copy-msg", "i-copy", "Copy"));
    actions.appendChild(iconBtn("regen-msg", "i-refresh", "Regenerate"));
    actions.appendChild(iconBtn("del-msg", "i-trash", "Delete from here"));
    actions.appendChild(rateButtons(m));
    row.appendChild(actions);

    if (animate && on("stream") && !reduceMotion()) {
      typewrite(answer, m.text, function () {});
    } else {
      answer.innerHTML = markdown(m.text); decorateSources(answer);
    }
    return row;
  }

  function typingEl() {
    var row = document.createElement("div"); row.className = "msg bot";
    var head = document.createElement("div"); head.className = "bot-head";
    head.innerHTML = '<span class="model-avatar"><svg viewBox="0 0 24 24"><use href="#i-mark"/></svg></span><span class="model-name">local-gpt</span>';
    row.appendChild(head);
    var a = document.createElement("div"); a.className = "answer";
    a.innerHTML = '<div class="typing"><i></i><i></i><i></i></div>';
    row.appendChild(a); return row;
  }

  var CARDS = [
    { icon: "#i-calc", title: "Do the math", prompt: "What is 17 times 24?" },
    { icon: "#i-brain", title: "Reason it out", prompt: "Is a whale a fish?" },
    { icon: "#i-code", title: "Generate code", prompt: "Write a Python function to reverse a string" },
    { icon: "#i-dice", title: "Roll the dice", prompt: "Roll 2d6" },
    { icon: "#i-clock", title: "Plan deep work", prompt: "Pomodoro for 90 minutes" },
    { icon: "#i-flask", title: "Cook something", prompt: "How do I cook pasta?" },
    { icon: "#i-heart", title: "Take a breath", prompt: "Help me calm down" },
    { icon: "#i-ruler", title: "Convert units", prompt: "Convert 5 km to miles" },
    { icon: "#i-spark", title: "Remember something", prompt: "Remember that I like tea" }
  ];
  function welcomeEl() {
    var w = document.createElement("div"); w.className = "welcome";
    w.innerHTML = '<div class="welcome-mark"><svg viewBox="0 0 24 24"><use href="#i-mark"/></svg></div>' +
      "<h1>What can I help you with?</h1>" +
      "<p>An offline assistant with memory, a calculator, a knowledge graph, a code library, skills, plugins and a small model trained from scratch on this machine.</p>" +
      '<div class="cards"></div>';
    var cards = $(".cards", w);
    CARDS.forEach(function (c, i) {
      var b = document.createElement("button"); b.type = "button"; b.className = "card";
      b.style.animationDelay = (i * 45) + "ms";
      b.innerHTML = '<span class="c-ico"><svg><use href="' + c.icon + '"/></svg></span>' +
        '<span class="c-title"></span><span class="c-desc"></span><span class="c-go"><svg><use href="#i-chevron"/></svg></span>';
      $(".c-title", b).textContent = c.title; $(".c-desc", b).textContent = c.prompt;
      b.addEventListener("click", function () { box.value = c.prompt; autoGrow(); ask(); });
      cards.appendChild(b);
    });
    return w;
  }

  /* -------------------------------------------------------------- sidebar -- */
  function renderSidebar() {
    convsEl.innerHTML = "";
    var term = searchTerm.trim().toLowerCase();
    var list = convos.filter(function (c) { return !term || (c.title || "").toLowerCase().indexOf(term) >= 0; });
    if (!list.length) {
      var e = document.createElement("div"); e.className = "empty";
      e.textContent = term ? "No matching chats" : "No conversations yet";
      convsEl.appendChild(e); return;
    }
    list.forEach(function (c, i) {
      var b = document.createElement("div");
      b.className = "conv" + (current && c.id === current.id ? " active" : "");
      b.setAttribute("role", "button"); b.tabIndex = 0;
      b.style.animationDelay = Math.min(i * 22, 200) + "ms";
      b.innerHTML = '<svg class="c-ico"><use href="#i-chat"/></svg><span class="txt"></span>' +
        '<button class="del" type="button" title="Delete"><svg><use href="#i-trash"/></svg></button>';
      $(".txt", b).textContent = c.title || "New chat";
      b.addEventListener("click", function (ev) { if (ev.target.closest(".del")) return; openChat(c.id); });
      b.addEventListener("keydown", function (ev) { if (ev.key === "Enter") openChat(c.id); });
      $(".del", b).addEventListener("click", function (ev) { ev.stopPropagation(); deleteChat(c.id); });
      convsEl.appendChild(b);
    });
  }

  function newChat() {
    current = { id: uid(), session: uid(), title: "New chat", msgs: [], ts: Date.now() };
    renderSidebar(); renderThread(); closeSettings(); document.body.classList.remove("nav");
    closePalette(); box.focus();
  }
  function openChat(id) {
    var f = null;
    for (var i = 0; i < convos.length; i++) if (convos[i].id === id) { f = convos[i]; break; }
    if (!f) return;
    current = f; renderSidebar(); renderThread(); closeSettings();
    document.body.classList.remove("nav"); closePalette(); box.focus();
  }
  function resetSession(id) {
    // The server keeps each chat's history (and attachments) in memory under
    // the session id; deleting a chat in the browser should drop it there too.
    if (!id) return;
    try {
      fetch("/api/reset", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session: id })
      }).catch(function () {});
    } catch (e) {}
  }
  function deleteChat(id) {
    var gone = null;
    for (var i = 0; i < convos.length; i++) if (convos[i].id === id) { gone = convos[i]; break; }
    convos = convos.filter(function (c) { return c.id !== id; });
    save();
    if (gone) resetSession(gone.session);
    if (current && current.id === id) {
      if (convos.length) current = convos[0]; else { newChat(); toast("Conversation deleted", "#i-trash"); return; }
    }
    renderSidebar(); renderThread(); toast("Conversation deleted", "#i-trash");
  }
  function clearCurrent() {
    if (!current) return;
    resetSession(current.session);
    current.msgs = []; current.title = "New chat"; save();
    renderSidebar(); renderThread(); toast("Conversation cleared", "#i-trash");
  }

  function renderThread() {
    stream.innerHTML = "";
    titleEl.textContent = (current && current.title) || "New chat";
    if (current && current.msgs.length) {
      var n = current.msgs.length;
      subEl.textContent = n + (n === 1 ? " message" : " messages") + " · " + (on("web") && webAvailable ? "web on" : "offline");
    } else { subEl.textContent = "offline · private · on your machine"; }
    if (!current || !current.msgs.length) { stream.appendChild(welcomeEl()); return; }
    current.msgs.forEach(function (m, i) { stream.appendChild(messageEl(m, false, i)); });
    scrollDown(false);
  }
  function scrollDown(smooth, force) {
    if (!thread) return;
    if (!force && !on("autoScroll")) return;
    var top = thread.scrollHeight;
    if (smooth && !reduceMotion() && thread.scrollTo) thread.scrollTo({ top: top, behavior: "smooth" });
    else thread.scrollTop = top;
  }

  /* ---------------------------------------------------------------- misc -- */
  function toast(msg, icon) {
    var t = document.createElement("div"); t.className = "toast";
    t.innerHTML = '<svg><use href="' + (icon || "#i-check") + '"/></svg><span></span>';
    $("span", t).textContent = msg; toastsEl.appendChild(t);
    setTimeout(function () { t.classList.add("out"); setTimeout(function () { t.remove(); }, 320); }, 1900);
  }
  function copyText(text, onDone) {
    var done = onDone || function () {};
    function fallback() {
      var ta = document.createElement("textarea"); ta.value = text; ta.setAttribute("readonly", "");
      ta.style.position = "fixed"; ta.style.top = "-1000px"; document.body.appendChild(ta);
      ta.select(); try { document.execCommand("copy"); } catch (e) {} ta.remove(); done();
    }
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, fallback);
    else fallback();
  }
  function flashCopied(btn, isCode) {
    if (isCode) {
      var span = btn.querySelector("span");
      if (span) { span.textContent = "Copied"; btn.classList.add("done"); setTimeout(function () { span.textContent = "Copy"; btn.classList.remove("done"); }, 1400); }
    } else {
      btn.innerHTML = '<svg><use href="#i-check"/></svg>';
      setTimeout(function () { btn.innerHTML = '<svg><use href="#i-copy"/></svg>'; }, 1400);
    }
    toast("Copied to clipboard");
  }
  function autoGrow() { box.style.height = "auto"; box.style.height = Math.min(box.scrollHeight, 220) + "px"; }

  /* ----------------------------------------------------------- attachments -- */
  function formatSize(bytes) {
    if (bytes == null) return "";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }
  function renderAttachments() {
    attachList.textContent = "";
    if (!attachments.length) { attachList.hidden = true; return; }
    attachList.hidden = false;
    attachments.forEach(function (a, i) {
      var chip = document.createElement("div");
      chip.className = "attachment-chip";
      chip.innerHTML =
        '<span class="att-name">' + escHtml(a.name) + '</span>' +
        '<span class="att-size">' + formatSize(a.size) + '</span>' +
        '<button class="att-remove" type="button" title="Remove"><svg><use href="#i-x"/></svg></button>';
      $(".att-remove", chip).addEventListener("click", function (ev) {
        ev.stopPropagation(); removeAttachment(i);
      });
      attachList.appendChild(chip);
    });
  }
  function addAttachment(file) {
    if (attachments.length >= 5) {
      toast("Up to 5 files per message", "#i-paperclip"); return;
    }
    attachments.push({ file: file, name: file.name, size: file.size || 0 });
    renderAttachments();
    toast("Attached " + escHtml(file.name), "#i-paperclip");
  }
  function removeAttachment(i) {
    attachments.splice(i, 1);
    renderAttachments();
  }
  function clearAttachments() {
    attachments = [];
    renderAttachments();
  }

  /* --------------------------------------------------------------- theme -- */
  function effectiveTheme() {
    return SET.theme === "system" ? ((darkMedia && darkMedia.matches) ? "dark" : "light") : SET.theme;
  }
  function applyAccent() {
    var a = ACCENTS[SET.accent] || ACCENTS.auto;
    var v = a[effectiveTheme() === "dark" ? "dark" : "light"];
    var s = document.documentElement.style;
    s.setProperty("--accent", v[0]);
    s.setProperty("--accent-2", v[1]);
    s.setProperty("--accent-soft", v[2]);
    s.setProperty("--accent-ring", v[3]);
  }
  function applyTheme() {
    var t = effectiveTheme();
    document.documentElement.setAttribute("data-theme", t);
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", t === "dark" ? "#121211" : "#f8f7f4");
    applyAccent();
    updateSettingsUI();
  }
  function applyChrome() {
    document.body.setAttribute("data-density", SET.density);
    document.body.setAttribute("data-codewrap", on("codeWrap") ? "1" : "0");
    document.body.setAttribute("data-motion", on("motion") ? "on" : "off");
    document.body.setAttribute("data-bg", SET.bg);
    document.body.setAttribute("data-size", SET.size);
    document.body.classList.toggle("reasoning-on", on("reasoning"));
  }
  function setTheme(p) {
    SET.theme = ["system", "light", "dark"].indexOf(p) >= 0 ? p : "system";
    store.setRaw(KEYS.theme, SET.theme); applyTheme();
  }
  function setAccent(name) {
    if (!ACCENTS[name]) name = "auto";
    setSetting("accent", name); applyAccent(); updateSettingsUI();
  }
  function cycleTheme() {
    var order = ["system", "light", "dark"];
    setTheme(order[(order.indexOf(SET.theme) + 1) % order.length]);
    toast("Theme: " + SET.theme, SET.theme === "dark" ? "#i-moon" : SET.theme === "light" ? "#i-sun" : "#i-monitor");
  }
  if (darkMedia) {
    var onScheme = function () { if (SET.theme === "system") applyTheme(); };
    if (darkMedia.addEventListener) darkMedia.addEventListener("change", onScheme);
    else if (darkMedia.addListener) darkMedia.addListener(onScheme);
  }

  function setReasoning(v) {
    setBool("reasoning", v);
    document.body.classList.toggle("reasoning-on", on("reasoning"));
    $$(".reasoning").forEach(function (d) { d.style.display = on("reasoning") ? "" : "none"; });
    updateSettingsUI();
  }
  function setWeb(v) {
    if (v && !webAvailable) { toast("Web search is unavailable on this server (started with --no-web)", "#i-globe"); return; }
    setBool("web", v);
    renderThreadSubtitle(); updateChips(); updateSettingsUI();
  }
  function setMode(name) { setSetting("mode", MODE_ORDER.indexOf(name) < 0 ? "balanced" : name); updateChips(); updateSettingsUI(); }
  function cycleMode() { setMode(MODE_ORDER[(MODE_ORDER.indexOf(SET.mode) + 1) % MODE_ORDER.length]); }
  function setDensity(d) { setSetting("density", DENSITIES.indexOf(d) < 0 ? "comfortable" : d); applyChrome(); updateSettingsUI(); }
  function setBg(v) { setSetting("bg", BGS.indexOf(v) < 0 ? "medium" : v); applyChrome(); updateSettingsUI(); }
  function setSize(v) { setSetting("size", SIZES.indexOf(v) < 0 ? "medium" : v); applyChrome(); updateSettingsUI(); }
  function renderThreadSubtitle() {
    if (!current || !current.msgs.length) return;
    var n = current.msgs.length;
    subEl.textContent = n + (n === 1 ? " message" : " messages") + " · " + (on("web") && webAvailable ? "web on" : "offline");
  }
  function updateChips() {
    if (modeChip) { modeChip.classList.toggle("on", SET.mode !== "balanced"); if (modeChipText) modeChipText.textContent = MODE_LABEL[SET.mode]; }
    if (webChip) { webChip.classList.toggle("on", on("web")); webChip.classList.toggle("disabled", !webAvailable); if (webChipText) webChipText.textContent = on("web") ? "Web" : "Offline"; }
    if (webBtn) { webBtn.classList.toggle("on", on("web")); webBtn.classList.toggle("disabled", !webAvailable); }
  }
  function updateSettingsUI() {
    if (webToggle) webToggle.setAttribute("aria-checked", (webAvailable && on("web")) ? "true" : "false");
    if (webSwitch) webSwitch.classList.toggle("on", webAvailable && on("web"));
    if (webDesc) webDesc.textContent = !webAvailable
      ? "Unavailable on this server (restart webchat.py without --no-web)."
      : (on("web") ? "On by default — the web is only reached when local knowledge runs out."
                    : "Off — the assistant stays entirely offline.");
    if (reasonToggle) reasonToggle.setAttribute("aria-checked", on("reasoning") ? "true" : "false");
    if (reasonSwitch) reasonSwitch.classList.toggle("on", on("reasoning"));
    if (reasonBtn) reasonBtn.classList.toggle("on", on("reasoning"));
    if (streamSwitch) streamSwitch.classList.toggle("on", on("stream"));
    if (sendEnterSwitch) sendEnterSwitch.classList.toggle("on", on("sendEnter"));
    if (autoScrollSwitch) autoScrollSwitch.classList.toggle("on", on("autoScroll"));
    if (codeWrapSwitch) codeWrapSwitch.classList.toggle("on", on("codeWrap"));
    if (timestampsSwitch) timestampsSwitch.classList.toggle("on", on("timestamps"));
    if (motionSwitch) motionSwitch.classList.toggle("on", on("motion"));
    if (composerHints) {
      composerHints.innerHTML = on("sendEnter")
        ? "<kbd>Enter</kbd> to send · <kbd>Shift</kbd>+<kbd>Enter</kbd> for a new line"
        : "<kbd>Enter</kbd> for a new line";
    }
    if (exportDesc) exportDesc.textContent = "Download " + convos.length + (convos.length === 1 ? " chat" : " chats") + " as a JSON file.";
    $$(".seg-btn").forEach(function (b) {
      var tv = b.getAttribute("data-theme-value"), mv = b.getAttribute("data-mode-value"),
          dv = b.getAttribute("data-density-value"), bv = b.getAttribute("data-bg-value"),
          sv = b.getAttribute("data-size-value");
      b.classList.toggle("on", (tv && tv === SET.theme) || (mv && mv === SET.mode) ||
        (dv && dv === SET.density) || (bv && bv === SET.bg) || (sv && sv === SET.size));
    });
    if (accentSwatches) $$(".swatch", accentSwatches).forEach(function (b) { b.classList.toggle("on", b.getAttribute("data-accent") === SET.accent); });
    updateChips();
  }

  /* ------------------------------------------------------- settings view -- */
  function setTab(name) {
    $$(".set-nav-item", setNav).forEach(function (b) { b.classList.toggle("on", b.getAttribute("data-tab") === name); });
    $$(".set-pane", $("#setPanes")).forEach(function (p) { p.classList.toggle("on", p.getAttribute("data-pane") === name); });
    if (name === "skills") renderExtensions();
  }
  function openSettings() {
    mainEl.classList.add("settings-open");
    settingsView.setAttribute("aria-hidden", "false");
    updateSettingsUI();
    renderExtensions();
    document.body.classList.remove("nav");
  }
  function closeSettings() {
    mainEl.classList.remove("settings-open");
    settingsView.setAttribute("aria-hidden", "true");
  }

  /* ------------------------------------------- skills & plugins (settings) -- */
  function extItem(icon, name, desc) {
    var el = document.createElement("div"); el.className = "ext-item";
    el.innerHTML = '<span class="ext-ico"><svg><use href="' + icon + '"/></svg></span>' +
      '<span class="ext-text"><span class="ext-name"></span><span class="ext-desc"></span></span>';
    $(".ext-name", el).textContent = name;
    var d = $(".ext-desc", el);
    if (desc) d.textContent = desc; else d.remove();
    return el;
  }
  function extEmpty(text) {
    var e = document.createElement("div"); e.className = "ext-empty"; e.textContent = text; return e;
  }
  var extensionsRequested = false;
  function renderExtensions() {
    if (!skillsList || !pluginsList) return;
    var fill = function (list, items, kind) {
      list.textContent = "";
      if (!items.length) { list.appendChild(extEmpty("No " + kind + " loaded.")); return; }
      items.forEach(function (it) {
        var name = it.name || it.id || "unnamed";
        list.appendChild(extItem(kind === "skills" ? "#i-flask" : "#i-puzzle", name, it.description));
      });
    };
    if (extensionsRequested) return;
    extensionsRequested = true;
    fetch("/api/extensions").then(function (r) { return r.json(); }).then(function (d) {
      extensionsRequested = false;
      fill(skillsList, (d && d.skills) || [], "skills");
      fill(pluginsList, (d && d.plugins) || [], "plugins");
    }).catch(function () {
      extensionsRequested = false;
      skillsList.textContent = ""; pluginsList.textContent = "";
      skillsList.appendChild(extEmpty("Could not reach the local server."));
      pluginsList.appendChild(extEmpty("Could not reach the local server."));
    });
  }

  function exportConversations() {
    var data = { app: "local-gpt", exported: new Date().toISOString(), conversations: convos };
    var blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a"); a.href = url; a.download = "local-gpt-conversations.json";
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    toast("Conversations exported", "#i-download");
  }
  function exportCurrentChat() {
    if (!current) { toast("Nothing to export", "#i-download"); return; }
    var url = "/api/export?session=" + encodeURIComponent(current.session) + "&format=zip";
    fetch(url).then(function (r) {
      if (!r.ok) {
        throw new Error(r.status === 404
          ? "this chat is no longer held by the server (it is lost when the server restarts)"
          : "server said " + r.status);
      }
      return r.blob();
    }).then(function (blob) {
      var downloadUrl = URL.createObjectURL(blob);
      var a = document.createElement("a"); a.href = downloadUrl;
      a.download = "local-gpt-" + current.session + ".zip";
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(function () { URL.revokeObjectURL(downloadUrl); }, 1000);
      toast("Chat exported as ZIP", "#i-download");
    }).catch(function (err) {
      toast("Export failed: " + err, "#i-download");
    });
  }
  function clearAll() {
    if (!convos.length) { toast("Nothing to delete", "#i-trash"); return; }
    if (!window.confirm("Delete all " + convos.length + " conversations? This cannot be undone.")) return;
    convos.forEach(function (c) { resetSession(c.session); });
    convos = []; save(); newChat(); renderSidebar(); toast("All conversations deleted", "#i-trash");
  }
  function resetSettings() {
    if (!window.confirm("Reset every setting to its default?")) return;
    Object.keys(KEYS).forEach(function (k) { store.del(KEYS[k]); SET[k] = DEFAULTS[k]; });
    applyTheme(); applyChrome(); renderThread(); updateSettingsUI();
    toast("Settings reset", "#i-refresh");
  }

  /* ----------------------------------------------------- command palette -- */
  var paletteItems = [], paletteSel = 0;
  function commands() {
    var list = [
      { label: "New chat", icon: "#i-plus", sub: "command", run: newChat },
      { label: "Open settings", icon: "#i-gear", sub: "command", run: openSettings },
      { label: "Open skills & plugins", icon: "#i-puzzle", sub: "command", run: function () { openSettings(); setTab("skills"); } },
      { label: "Cycle theme (" + SET.theme + ")", icon: "#i-sun", sub: "command", run: cycleTheme },
      { label: (on("reasoning") ? "Hide" : "Show") + " reasoning timeline", icon: "#i-brain", sub: "command", run: function () { setReasoning(!on("reasoning")); } },
      { label: (on("web") ? "Disable" : "Enable") + " web search", icon: "#i-globe", sub: "command", run: function () { setWeb(!on("web")); } },
      { label: "Cycle generation mode (" + MODE_LABEL[SET.mode] + ")", icon: "#i-spark", sub: "command", run: cycleMode },
      { label: "Open training progress", icon: "#i-chart", sub: "link", run: function () { window.open("/progress", "_blank"); } },
      { label: "Export conversations", icon: "#i-download", sub: "command", run: exportConversations },
      { label: "Export current chat as ZIP", icon: "#i-download", sub: "command", run: exportCurrentChat },
      { label: "Clear this conversation", icon: "#i-trash", sub: "command", run: clearCurrent },
      { label: "Toggle sidebar", icon: "#i-panel", sub: "command", run: toggleCollapse }
    ];
    return list;
  }
  function addPaletteItem(label, icon, sub, run) {
    var el = document.createElement("div"); el.className = "p-item";
    el.innerHTML = '<span class="p-ico"><svg><use href="' + icon + '"/></svg></span><span class="p-label"></span><span class="p-sub"></span>';
    $(".p-label", el).textContent = label; $(".p-sub", el).textContent = sub;
    el.addEventListener("click", function () { closePalette(); run(); });
    paletteItems.push({ el: el, run: run }); paletteResults.appendChild(el);
  }
  function selectPalette(i) {
    if (!paletteItems.length) return;
    paletteSel = (i + paletteItems.length) % paletteItems.length;
    paletteItems.forEach(function (it, k) { it.el.classList.toggle("sel", k === paletteSel); });
    var el = paletteItems[paletteSel].el; if (el.scrollIntoView) el.scrollIntoView({ block: "nearest" });
  }
  function renderPalette(q) {
    paletteResults.textContent = ""; paletteItems = []; paletteSel = 0;
    var term = (q || "").trim().toLowerCase();
    commands().forEach(function (c) { if (!term || c.label.toLowerCase().indexOf(term) >= 0) addPaletteItem(c.label, c.icon, c.sub, c.run); });
    if (term) convos.forEach(function (c) { if (paletteItems.length >= 20) return; if ((c.title || "").toLowerCase().indexOf(term) >= 0) addPaletteItem(c.title, "#i-chat", "chat", function () { openChat(c.id); }); });
    if (!paletteItems.length) { var e = document.createElement("div"); e.className = "p-empty"; e.textContent = "No matches"; paletteResults.appendChild(e); return; }
    selectPalette(0);
  }
  function openPalette() {
    palettePanel.classList.add("open"); palettePanel.setAttribute("aria-hidden", "false");
    paletteIn.value = ""; renderPalette(""); setTimeout(function () { paletteIn.focus(); }, 30);
  }
  function closePalette() { palettePanel.classList.remove("open"); palettePanel.setAttribute("aria-hidden", "true"); }
  function toggleCollapse() {
    if (window.innerWidth <= 760) document.body.classList.toggle("nav");
    else document.body.classList.toggle("collapsed");
  }

  /* ---------------------------------------------------------------- polls -- */
  function pollTrain() {
    fetch("/api/train").then(function (r) { return r.json(); }).then(function (d) {
      if (!d || !d.total) { trainingWidget.hidden = true; return; }
      trainingWidget.hidden = false;
      trainingFill.style.width = Math.min(100, d.pct) + "%";
      trainingPct.textContent = d.pct.toFixed(1) + "%";
      var right = d.eta ? "ETA " + d.eta : (d.rate ? d.rate.toFixed(2) + " st/s" : "");
      trainingSub.innerHTML = "<span>step " + fmtInt(d.step) + " / " + fmtInt(d.total) + "</span><span>" + right + "</span>";
    }).catch(function () { trainingWidget.hidden = true; });
  }
  function pollHealth() {
    fetch("/api/health").then(function (r) { return r.json(); }).then(function (d) {
      var ok = d && d.ok;
      onlineDot.className = "dot " + (ok ? "on" : "off");
      statusTxt.textContent = ok ? "online" : "offline";
      webAvailable = !!(d && d.web);
      if (!webAvailable && on("web")) setBool("web", false);
      if (aboutLayers) aboutLayers.textContent = d && d.layers ? d.layers : "code · brain · retrieval · model";
      renderThreadSubtitle(); updateSettingsUI();
    }).catch(function () {
      onlineDot.className = "dot off"; statusTxt.textContent = "offline"; webAvailable = false;
      if (on("web")) setBool("web", false);
      if (aboutLayers) aboutLayers.textContent = "local server not reachable";
      updateSettingsUI();
    });
  }

  /* ------------------------------------------------------------- send/ask -- */
  function ask() {
    var text = box.value.trim();
    if (!text || busy) return;
    if (!current) current = { id: uid(), session: uid(), title: "New chat", msgs: [], ts: Date.now() };
    // Capture the conversation this request belongs to: the user can open
    // another chat while the reply is in flight, and the reply must not be
    // appended to whichever chat happens to be `current` when it arrives.
    var conv = current;
    var first = conv.msgs.length === 0;
    if (first) {
      conv.title = text.slice(0, 48); conv.ts = Date.now();
      if (!convos.some(function (c) { return c.id === conv.id; })) convos.unshift(conv);
      titleEl.textContent = conv.title;
    }
    var userMsg = { role: "user", text: text, ts: Date.now() };
    if (attachments.length) {
      userMsg.attachments = attachments.map(function (a) {
        return { name: a.name, size: a.size };
      });
    }
    conv.msgs.push(userMsg); save();
    if (first) { stream.innerHTML = ""; stream.appendChild(messageEl(userMsg, false, conv.msgs.length - 1)); }
    else { stream.appendChild(messageEl(userMsg, true, conv.msgs.length - 1)); }
    renderSidebar(); scrollDown(true, true);
    box.value = ""; autoGrow();

    busy = true; form.classList.add("sending"); sendBtn.title = "Stop";
    inflight = window.AbortController ? new AbortController() : null;
    var signal = inflight ? inflight.signal : undefined;
    var pending = typingEl(); stream.appendChild(pending); scrollDown(true, true);

    var promise;
    if (attachments.length) {
      var fd = new FormData();
      fd.append("message", text);
      fd.append("session", conv.session);
      fd.append("web", on("web") ? "1" : "0");
      fd.append("mode", SET.mode);
      attachments.forEach(function (a) { fd.append("files[]", a.file); });
      promise = fetch("/api/chat", { method: "POST", body: fd, signal: signal });
    } else {
      promise = fetch("/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" },
        signal: signal,
        body: JSON.stringify({ message: text, session: conv.session, web: on("web"), mode: SET.mode })
      });
    }
    promise.then(function (r) { return r.json(); })
      .then(function (data) {
        finish(data && data.reply ? data.reply : "(no reply)", (data && data.source) || "model", (data && data.thinking) || [], true);
      })
      .catch(function (err) {
        if (err && err.name === "AbortError") { finish("Stopped.", "stopped", [], false); return; }
        finish("I couldn't reach the local server (" + err + ").", "error", [], false);
      });

    function finish(reply, source, thinking, ok) {
      // A failed request keeps the picked files, so the user can simply retry.
      if (ok !== false) clearAttachments();
      var msg = { role: "bot", text: reply, source: source, thinking: thinking, ts: Date.now() };
      conv.msgs.push(msg); save();
      pending.remove();
      if (current === conv) {
        stream.appendChild(messageEl(msg, true, conv.msgs.length - 1));
        renderThreadSubtitle(); scrollDown(true, true);
      }
      renderSidebar();
      busy = false; inflight = null; sendBtn.title = "Send";
      form.classList.remove("sending"); box.focus();
    }
  }

  function regenerate(row) {
    if (busy || !current) return;
    var idx = parseInt(row.getAttribute("data-idx"), 10);
    if (isNaN(idx) || idx < 0 || idx >= current.msgs.length) return;
    var j = idx; while (j >= 0 && current.msgs[j].role !== "user") j--;
    if (j < 0) return;
    var text = current.msgs[j].text;
    current.msgs = current.msgs.slice(0, j); save(); renderThread();
    box.value = text; autoGrow(); ask();
  }

  function trimFrom(idx) {
    if (!current) return false;
    current.msgs = current.msgs.slice(0, idx);
    save();
    // The server keeps its own copy of the conversation; reset it so the next
    // reply does not continue from messages the user just removed.
    resetSession(current.session);
    renderThread(); renderSidebar();
    return true;
  }
  function deleteFrom(idx) {
    if (busy) { toast("Wait for the reply first", "#i-info"); return; }
    if (trimFrom(idx)) toast("Messages deleted", "#i-trash");
  }
  function editFrom(idx) {
    if (busy) { toast("Wait for the reply first", "#i-info"); return; }
    var msg = current && current.msgs[idx];
    if (!msg || msg.role !== "user") return;
    var text = msg.text;
    if (trimFrom(idx)) { box.value = text; autoGrow(); box.focus(); }
  }

  /* ----------------------------------------------------------------- init -- */
  function buildSwatches() {
    if (!accentSwatches) return;
    Object.keys(ACCENTS).forEach(function (key) {
      var b = document.createElement("button");
      b.type = "button"; b.className = "swatch"; b.setAttribute("data-accent", key);
      b.title = key === "auto"
        ? "Auto accent — purple in light mode, orange in dark mode"
        : ACCENTS[key].name;
      b.style.background = key === "auto"
        ? "linear-gradient(140deg, #f08a3c, #6d28d9)"
        : "linear-gradient(140deg, " + ACCENTS[key].light[1] + ", " + ACCENTS[key].light[0] + ")";
      b.addEventListener("click", function () { setAccent(key); toast(ACCENTS[key].name + " accent", "#i-paint"); });
      accentSwatches.appendChild(b);
    });
  }

  function init() {
    buildSwatches();
    applyTheme(); applyChrome();
    if (store.raw("lg_collapsed_v2", "0") === "1" && window.innerWidth > 760) document.body.classList.add("collapsed");
    if (convos.length) current = convos[0];
    renderSidebar(); renderThread();

    form.addEventListener("submit", function (e) { e.preventDefault(); ask(); });
    sendBtn.addEventListener("click", function (e) {
      // While a reply is pending the same button stops it.
      if (busy && inflight) { e.preventDefault(); inflight.abort(); }
    });
    titleEl.addEventListener("dblclick", function () {
      if (!current) return;
      var name = window.prompt("Rename this chat", current.title || "New chat");
      if (name === null) return;
      current.title = name.trim().slice(0, 80) || "New chat";
      save(); titleEl.textContent = current.title; renderSidebar();
    });
    box.addEventListener("input", autoGrow);
    attachBtn.addEventListener("click", function () { attachInput.click(); });
    attachInput.addEventListener("change", function () {
      Array.prototype.forEach.call(attachInput.files || [], addAttachment);
      attachInput.value = "";   // allow re-selecting the same file again
    });
    box.addEventListener("keydown", function (e) {
      if (e.key === "Enter" && !e.shiftKey && on("sendEnter")) { e.preventDefault(); ask(); }
    });

    $("#newChatBtn").addEventListener("click", newChat);
    $("#brandBtn").addEventListener("click", newChat);
    $("#menuBtn").addEventListener("click", function () { document.body.classList.toggle("nav"); });
    $("#closeNavBtn").addEventListener("click", function () { document.body.classList.remove("nav"); });
    $("#collapseBtn").addEventListener("click", function () {
      var collapsed = !document.body.classList.contains("collapsed");
      document.body.classList.toggle("collapsed");
      store.setRaw("lg_collapsed_v2", collapsed ? "1" : "0");
    });
    if (backdrop) backdrop.addEventListener("click", function () { document.body.classList.remove("nav"); });

    $("#settingsBtn").addEventListener("click", openSettings);
    $("#settingsBtnTop").addEventListener("click", openSettings);
    $("#settingsBack").addEventListener("click", closeSettings);
    $("#clearChatBtn").addEventListener("click", clearCurrent);
    setNav.addEventListener("click", function (e) {
      var b = e.target.closest ? e.target.closest(".set-nav-item") : null;
      if (b) setTab(b.getAttribute("data-tab"));
    });

    reasonBtn.addEventListener("click", function () { setReasoning(!on("reasoning")); });
    webBtn.addEventListener("click", function () { if (!webAvailable) { toast("Web search is unavailable", "#i-globe"); return; } setWeb(!on("web")); toast(on("web") ? "Web search on" : "Offline mode", "#i-globe"); });

    webToggle.addEventListener("click", function () { setWeb(!on("web")); });
    reasonToggle.addEventListener("click", function () { setReasoning(!on("reasoning")); });
    $("#streamToggle").addEventListener("click", function () { setBool("stream", !on("stream")); updateSettingsUI(); });
    $("#sendEnterToggle").addEventListener("click", function () { setBool("sendEnter", !on("sendEnter")); updateSettingsUI(); });
    $("#autoScrollToggle").addEventListener("click", function () { setBool("autoScroll", !on("autoScroll")); updateSettingsUI(); });
    $("#codeWrapToggle").addEventListener("click", function () { setBool("codeWrap", !on("codeWrap")); applyChrome(); updateSettingsUI(); });
    $("#timestampsToggle").addEventListener("click", function () { setBool("timestamps", !on("timestamps")); updateSettingsUI(); renderThread(); });
    $("#motionToggle").addEventListener("click", function () { setBool("motion", !on("motion")); applyChrome(); updateSettingsUI(); });
    $("#exportBtn").addEventListener("click", exportConversations);
    $("#exportZipBtn").addEventListener("click", exportCurrentChat);
    $("#clearAllBtn").addEventListener("click", clearAll);
    $("#resetBtn").addEventListener("click", resetSettings);
    $("#aboutTrainBtn").addEventListener("click", function () { window.open("/progress", "_blank"); });

    $$(".seg-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        if (b.getAttribute("data-theme-value")) setTheme(b.getAttribute("data-theme-value"));
        else if (b.getAttribute("data-mode-value")) setMode(b.getAttribute("data-mode-value"));
        else if (b.getAttribute("data-density-value")) setDensity(b.getAttribute("data-density-value"));
        else if (b.getAttribute("data-bg-value")) setBg(b.getAttribute("data-bg-value"));
        else if (b.getAttribute("data-size-value")) setSize(b.getAttribute("data-size-value"));
      });
    });

    modeChip.addEventListener("click", cycleMode);
    webChip.addEventListener("click", function () { setWeb(!on("web")); });

    thread.addEventListener("scroll", function () {
      var far = thread.scrollHeight - (thread.scrollTop + thread.clientHeight);
      scrollBtn.classList.toggle("show", far > 240);
    });
    scrollBtn.addEventListener("click", function () { scrollDown(true, true); });


    searchIn.addEventListener("input", function () {
      searchTerm = searchIn.value || "";
      if (searchClr) searchClr.hidden = !searchTerm;
      renderSidebar();
    });
    searchClr.addEventListener("click", function () {
      searchIn.value = ""; searchTerm = "";
      searchClr.hidden = true;
      renderSidebar(); box.focus();
    });

    stream.addEventListener("click", function (e) {
      var copyBtn = e.target.closest(".copy-msg");
      if (copyBtn) {
        var grow = copyBtn.closest(".msg");
        var idx = parseInt(grow && grow.getAttribute("data-idx"), 10);
        var m = (current && !isNaN(idx) && current.msgs[idx]) ? current.msgs[idx] : null;
        copyText(m ? m.text : "", function () { flashCopied(copyBtn, false); });
      }
      var delBtn = e.target.closest(".del-msg");
      if (delBtn) {
        var drow = delBtn.closest(".msg");
        var didx = parseInt(drow && drow.getAttribute("data-idx"), 10);
        if (!isNaN(didx)) deleteFrom(didx);
        return;
      }
      var editBtn = e.target.closest(".edit-msg");
      if (editBtn) {
        var erow = editBtn.closest(".msg");
        var eidx = parseInt(erow && erow.getAttribute("data-idx"), 10);
        if (!isNaN(eidx)) editFrom(eidx);
        return;
      }
      // The buttons inside every code block (they used to have no handler).
      var codeBtn = e.target.closest(".code-wrap .copy-btn, .code-wrap .wrap-btn");
      if (codeBtn) {
        var codeWrap = codeBtn.closest(".code-wrap");
        if (codeBtn.classList.contains("wrap-btn")) {
          var wrapped = codeWrap.classList.toggle("wrapped");
          var label = codeBtn.querySelector("span");
          if (label) label.textContent = wrapped ? "Unwrap" : "Wrap";
        } else {
          var codeEl = codeWrap.querySelector("pre code");
          copyText(codeEl ? codeEl.textContent : "", function () { flashCopied(codeBtn, true); });
        }
      }
      var regenBtn = e.target.closest(".regen-msg");
      if (regenBtn) { var grow = regenBtn.closest(".msg"); if (grow) regenerate(grow); }
    });

    paletteScrim.addEventListener("click", closePalette);
    paletteIn.addEventListener("input", function () { renderPalette(paletteIn.value); });
    paletteIn.addEventListener("keydown", function (e) {
      if (!paletteItems.length) return;
      if (e.key === "ArrowDown") { e.preventDefault(); selectPalette(paletteSel + 1); }
      else if (e.key === "ArrowUp") { e.preventDefault(); selectPalette(paletteSel - 1); }
      else if (e.key === "Enter") {
        e.preventDefault(); var it = paletteItems[paletteSel];
        if (it) { closePalette(); it.run(); }
      }
      else if (e.key === "Escape") closePalette();
    });

    document.addEventListener("keydown", function (e) {
      var k = (e.key || "").toLowerCase();
      if ((e.ctrlKey || e.metaKey) && k === "k") {
        e.preventDefault(); document.body.classList.remove("nav");
        if (palettePanel.classList.contains("open")) closePalette(); else openPalette();
      } else if ((e.ctrlKey || e.metaKey) && k === ",") {
        e.preventDefault(); openSettings();
      } else if (e.key === "Escape") {
        if (palettePanel.classList.contains("open")) closePalette();
      }
    });

    pollHealth(); pollTrain();
    setInterval(pollHealth, 8000);
    setInterval(pollTrain, 5000);
  }

  init();
})();
