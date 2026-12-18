/* Embeddable chat widget.
 * <script src="https://YOUR-HOST/widget.js" data-bot-key="pk_..." defer></script>
 * Optional: data-api="https://YOUR-HOST" data-title="Ask us" data-color="#2457d6"
 */
(function () {
  const script = document.currentScript;
  const BOT_KEY = script.dataset.botKey;
  const API = (script.dataset.api || new URL(script.src).origin).replace(/\/$/, "");
  const COLOR = script.dataset.color || "#2457d6";
  const TITLE = script.dataset.title || "Ask us anything";
  let token = null;

  const host = document.createElement("div");
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `
  <style>
    :host { all: initial; }
    .btn { position: fixed; right: 20px; bottom: 20px; width: 56px; height: 56px; border-radius: 50%;
      background: ${COLOR}; color: #fff; border: 0; font: 600 24px system-ui; cursor: pointer;
      box-shadow: 0 6px 20px rgba(0,0,0,.2); z-index: 2147483000; }
    .panel { position: fixed; right: 20px; bottom: 88px; width: min(380px, calc(100vw - 40px));
      height: min(560px, calc(100vh - 120px)); background: #fff; border-radius: 14px; display: none;
      flex-direction: column; overflow: hidden; box-shadow: 0 12px 40px rgba(0,0,0,.25);
      font: 14px/1.45 system-ui, sans-serif; color: #1b1f24; z-index: 2147483000; }
    .panel.open { display: flex; }
    header { background: ${COLOR}; color: #fff; padding: 12px 16px; font-weight: 600; }
    .log { flex: 1; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 8px; }
    .msg { max-width: 85%; padding: 8px 12px; border-radius: 12px; white-space: pre-wrap; }
    .bot { background: #f1f3f6; align-self: flex-start; }
    .user { background: ${COLOR}; color: #fff; align-self: flex-end; }
    .src { font-size: 12px; color: #5b6573; margin-top: 4px; }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; }
    .chip { border: 1px solid #ccd3dd; background: #fff; border-radius: 14px; padding: 4px 10px;
      cursor: pointer; font: inherit; font-size: 12px; }
    .fb { font-size: 12px; color: #5b6573; }
    .fb button { border: 0; background: none; cursor: pointer; font-size: 13px; }
    form { display: flex; border-top: 1px solid #e3e7ed; }
    input { flex: 1; border: 0; padding: 12px; font: inherit; outline: none; }
    form button { border: 0; background: none; color: ${COLOR}; font-weight: 600; padding: 0 14px; cursor: pointer; }
  </style>
  <button class="btn" aria-label="Open chat">?</button>
  <div class="panel" role="dialog" aria-label="${TITLE}">
    <header></header>
    <div class="log" aria-live="polite"></div>
    <form><input placeholder="Type your question..." maxlength="1000" aria-label="Message"><button>Send</button></form>
  </div>`;
  document.body.appendChild(host);

  const $ = (s) => root.querySelector(s);
  const panel = $(".panel"), log = $(".log"), form = $("form"), input = $("input");
  $("header").textContent = TITLE;

  function bubble(cls, text) {
    const el = document.createElement("div");
    el.className = "msg " + cls;
    el.textContent = text;
    log.appendChild(el);
    log.scrollTop = log.scrollHeight;
    return el;
  }

  async function start() {
    const r = await fetch(API + "/v1/sessions", { method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify({ bot_key: BOT_KEY }) });
    if (!r.ok) { bubble("bot", "Chat is unavailable right now."); return; }
    const s = await r.json();
    token = s.session_token;
    bubble("bot", s.greeting);
    if (s.suggestions && s.suggestions.length) {
      const chips = document.createElement("div");
      chips.className = "chips";
      s.suggestions.forEach((q) => {
        const b = document.createElement("button");
        b.className = "chip"; b.type = "button"; b.textContent = q;
        b.onclick = () => { chips.remove(); send(q); };
        chips.appendChild(b);
      });
      log.appendChild(chips);
    }
  }

  async function send(text) {
    const chips = root.querySelector(".chips");
    if (chips) chips.remove();
    bubble("user", text);
    const el = bubble("bot", "…");
    let r;
    try {
      r = await fetch(API + "/v1/chat/stream", { method: "POST",
        headers: { "Content-Type": "application/json", Authorization: "Bearer " + token },
        body: JSON.stringify({ message: text }) });
    } catch (e) { el.textContent = "Connection problem, please try again."; return; }
    if (r.status === 401) { await start(); el.textContent = "Session renewed, please send again."; return; }
    if (!r.ok) { el.textContent = r.status === 429 ? "Too many messages, please wait a moment." : "Something went wrong."; return; }
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "", answer = "", final = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        const ev = (block.match(/^event: (.*)$/m) || [])[1];
        const data = JSON.parse((block.match(/^data: (.*)$/m) || [])[1] || "{}");
        if (ev === "token") { answer += data.text; el.textContent = answer; }
        if (ev === "done") final = data;
      }
      log.scrollTop = log.scrollHeight;
    }
    if (!final) return;
    el.textContent = final.answer;
    if (final.citations && final.citations.length) {
      const src = document.createElement("div");
      src.className = "src";
      src.textContent = "Sources: " + final.citations.map((c) => c.title).join(", ");
      el.appendChild(src);
    }
    if (["scope", "guard", "smalltalk"].includes(final.resolved_by)) return;
    const fb = document.createElement("div");
    fb.className = "fb";
    [["up", "👍"], ["down", "👎"]].forEach(([rating, label]) => {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = label; b.setAttribute("aria-label", "Rate " + rating);
      b.onclick = () => { fetch(API + "/v1/feedback", { method: "POST",
        headers: { "Content-Type": "application/json", Authorization: "Bearer " + token },
        body: JSON.stringify({ message_id: final.message_id, rating }) }); fb.textContent = "Thanks for the feedback"; };
      fb.appendChild(b);
    });
    log.appendChild(fb);
    log.scrollTop = log.scrollHeight;
  }

  $(".btn").onclick = async () => {
    panel.classList.toggle("open");
    if (panel.classList.contains("open")) { if (!token) await start(); input.focus(); }
  };
  form.onsubmit = (e) => {
    e.preventDefault();
    const t = input.value.trim();
    if (t && token) { input.value = ""; send(t); }
  };
})();
