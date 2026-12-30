"use strict";
/* The chat drawer (chat.js) on a small page stand-in that parses markup: a reply that was cut off, the keyboard focus over a redraw,
   the address of Salty's documentation search, and the Save button. */
(async () => {
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const web = f => fs.readFileSync(path.join(__dirname, "../web", f), "utf8");

/* ---- the stand-in: elements, a reader for the markup the page writes, [attr] and .class selectors, one active element ---- */
const VOID = /^(img|br|hr|input|path|circle|rect)$/;
const unesc = s => s.replace(/&(amp|lt|gt|quot|#39);/g, (_, k) => ({ amp: "&", lt: "<", gt: ">", quot: '"', "#39": "'" })[k]);
function makePage() {
  const doc = { readyState: "complete", activeElement: null, addEventListener() {} };
  class El {
    constructor(tag) {
      Object.assign(this, { tagName: tag.toUpperCase(), attrs: {}, children: [], parentElement: null, style: {}, on: {}, text: "", value: "", _html: "",
        hidden: false, inert: false, scrollTop: 0, scrollHeight: 500, clientHeight: 500 });
      if (tag === "template") this.content = this;
    }
    get dataset() { return Object.fromEntries(Object.entries(this.attrs).filter(([k]) => k.startsWith("data-")).map(([k, v]) => [k.slice(5), v])); }
    get classList() {
      const all = () => (this.attrs.class || "").split(/\s+/).filter(Boolean), put = xs => { this.attrs.class = xs.join(" "); };
      return { contains: c => all().includes(c), add: c => put([...new Set([...all(), c])]), remove: c => put(all().filter(x => x !== c)),
        toggle: (c, f = !all().includes(c)) => put(f ? [...new Set([...all(), c])] : all().filter(x => x !== c)) };
    }
    get textContent() { return this.text + this.children.map(c => c.textContent).join(""); }
    set textContent(v) { this.drop(); this.text = String(v); }
    get innerHTML() { return this._html; }
    set innerHTML(html) {
      this.drop(); this._html = html;
      let at = this;
      for (const [, end, tag, attrs, words] of html.matchAll(/<(\/?)([a-z][\w-]*)((?:\s+[\w:-]+(?:="[^"]*")?)*)\s*\/?>|([^<]+)/gi)) {
        if (words != null) { const t = new El("#text"); t.text = unesc(words); at.appendChild(t); }
        else if (end) at = at.parentElement;
        else {
          const el = new El(tag);
          for (const [, k, v = ""] of attrs.matchAll(/([\w:-]+)(?:="([^"]*)")?/g)) el.attrs[k] = unesc(v);
          at.appendChild(el);
          if (!VOID.test(tag)) at = el;
        }
      }
      assert.equal(at, this, `markup out of balance: ${html.slice(0, 200)}`);
    }
    drop() { this.leave(this.children); this.children = []; this.text = ""; }
    leave(gone) { if (gone.some(c => c.contains(doc.activeElement))) doc.activeElement = doc.body; }   // as a browser: a removed element loses the focus
    contains(x) { for (; x; x = x.parentElement) if (x === this) return true; return false; }
    setAttribute(k, v) { this.attrs[k] = String(v); }
    getAttribute(k) { return this.attrs[k] ?? null; }
    hasAttribute(k) { return k in this.attrs; }
    all() { return this.children.flatMap(c => [c, ...c.all()]); }
    fits(sel) {
      return sel.split(",").some(one => {
        const m = /^([a-z]*)((?:\.[\w-]+|\[[\w-]+(?:="[^"]*")?\])*)$/i.exec(one.trim().split(" ").pop());
        assert.ok(m, `the stand-in does not know the selector ${sel}`);
        return (!m[1] || this.tagName === m[1].toUpperCase()) && [...m[2].matchAll(/\.([\w-]+)|\[([\w-]+)(?:="([^"]*)")?\]/g)]
          .every(([, c, k, v]) => c ? this.classList.contains(c) : k in this.attrs && (v === undefined || this.attrs[k] === v));
      });
    }
    querySelectorAll(sel) { return this.all().filter(e => e.fits(sel)); }
    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
    closest(sel) { for (let e = this; e; e = e.parentElement) if (e.fits(sel)) return e; return null; }
    get firstElementChild() { return this.children.find(c => c.tagName !== "#TEXT") || null; }
    get lastElementChild() { return this.children.at(-1) || null; }
    append(...xs) { xs.forEach(x => this.appendChild(x)); }
    appendChild(x) { if (x.parentElement) x.parentElement.children.splice(x.parentElement.children.indexOf(x), 1); x.parentElement = this; this.children.push(x); return x; }
    replaceWith(x) { const p = this.parentElement; if (x.parentElement) x.remove(); p.leave([this]); p.children[p.children.indexOf(this)] = x; x.parentElement = p; this.parentElement = null; }
    remove() { const p = this.parentElement; if (!p) return; p.leave([this]); p.children.splice(p.children.indexOf(this), 1); this.parentElement = null; }
    addEventListener(type, fn) { (this.on[type] ||= []).push(fn); }
    focus(how) { doc.activeElement = this; doc.how = how; }
    click() { for (let e = this; e; e = e.parentElement) for (const fn of e.on.click || []) fn({ target: this }); }
  }
  doc.createElement = tag => new El(tag);
  doc.body = doc.activeElement = new El("body");
  return doc;
}

const words = (() => { const c = { window: {} }; vm.runInNewContext(web("i18n-en.js"), c); return c.window.BASALT_LOCALES.en.strings; })();
const CUT = words["chat.cut"];
assert.ok(CUT, "the line has its text");

/* one drawer over `store`; `answer(body, asked)` gives the pieces of a streamed reply, `get(url)` the JSON of a read,
   `read(n)` runs before the n-th piece is handed over */
function open({ store = new Map(), msgs, salty = false, answer, get, bar, read } = {}) {
  const document = makePage(), frames = [], urls = [], files = [];
  if (msgs) store.set("basalt.chat", JSON.stringify({ msgs, think: true, ctx: salty, draft: "" }));
  const enc = new TextEncoder();
  const ctx = {
    document, console, TextDecoder, AbortController, performance, encodeURIComponent, setTimeout: () => 1, clearTimeout() {},
    requestAnimationFrame: fn => frames.push(fn), cancelAnimationFrame: id => { frames[id - 1] = null; },
    sessionStorage: { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) },
    BTI18N: { lang: "en", tag: "en", onChange() {}, apply() {}, num: v => String(v), t: (k, p) => (words[k] || k).replace(/\{(\w+)\}/g, (m, x) => p?.[x] ?? m) },
    BTBar: { model: () => "m", snapshot: () => bar || null, refresh() {}, copy: async () => true },
    fetch: async (url, o) => {
      urls.push(url);
      if (o?.method !== "POST") return { ok: true, status: 200, json: async () => get?.(url) ?? { results: [] } };
      const parts = answer(JSON.parse(o.body)).map(d => ({ value: enc.encode(`data: ${JSON.stringify(d)}\n\n`), done: false }));
      let n = 0;
      return { ok: true, status: 200, body: { getReader: () => ({ read: async () => { read?.(++n); return parts.shift() || { done: true }; } }) } };
    },
  };
  vm.runInNewContext(web("marked.js"), ctx);
  vm.runInNewContext(web("chat.js") + "\nglobalThis.BTChat = BTChat;", ctx);
  vm.runInNewContext(web("chat-save.js"), ctx);
  ctx.chatDownload = (name, text) => files.push({ name, text });
  const root = document.body.children[0], $ = sel => root.querySelector(sel);
  const draw = () => { while (frames.length) frames.shift()?.(); };
  const settle = async () => { for (let i = 0; i < 40; i++) await new Promise(r => setImmediate(r)); draw(); };
  const say = async text => { $("textarea").value = text; $("[data-send]").click(); await settle(); };
  ctx.BTChat.toggle(); draw();
  return { ctx, document, store, urls, files, root, $, draw, settle, say, msgs: () => ctx.BTChat.state().msgs, text: () => $(".clog").textContent };
}
const part = (delta, finish_reason = null) => ({ choices: [{ delta, finish_reason }] });

/* ---- a reply that was cut off says so ---- */
{
  let finish = "length", delta = { content: "half a wor" };
  const h = open({ answer: () => [part(delta), part({}, finish)] });
  await h.say("write");
  assert.ok(h.text().includes("half a wor") && h.text().includes(CUT), "a reply that ended with 'length' draws the line");
  finish = "stop";
  await h.say("again");
  assert.equal(h.text().split(CUT).length - 1, 1, "a finished reply has no line, and the cut one keeps its own");
  assert.ok(open({ store: h.store }).text().includes(CUT), "the line is there after a reload");
  // the thinking alone filled the room: no answer at all, and the line still says why
  finish = "length"; delta = { reasoning_content: "hmm" };
  const t = open({ answer: () => [part(delta), part({}, finish)] });
  await t.say("think");
  assert.ok(t.text().includes(CUT));
  assert.ok(!t.$(".failed"), "a cut reply is part of the conversation");
  // Salty: cut in the round after his tools
  const s = open({ msgs: [], salty: true, answer: b => b.messages.at(-1).role === "tool" ? [part({ content: "so far" }), part({}, "length")]
    : [part({ tool_calls: [{ index: 0, id: "c", function: { name: "read_doc", arguments: '{"path":"running.md"}' } }] }), part({}, "tool_calls")] });
  await s.say("why");
  assert.ok(s.text().includes("so far") && s.text().includes(CUT));
  // the mark is part of what decides about a redraw: a turn already drawn takes it up
  const d = open({ msgs: [{ role: "user", content: "q" }, { role: "assistant", content: "a", stats: { tokens: 1 } }] });
  assert.ok(!d.text().includes(CUT));
  d.msgs()[1].cut = true; d.$("[data-think]").click(); d.ctx.BTChat.toggle(); d.ctx.BTChat.toggle(); d.draw();
  assert.ok(d.text().includes(CUT));
}

/* ---- a reload in the middle of a reply: the half reply says that it was stopped, on the page and in the saved file ---- */
{
  const STOP = words["chat.stopped"], q = { role: "user", content: "q" };
  const load = m => { const h = open({ msgs: [q, m] }); h.$("[data-save]").click(); return [h.text().split(STOP).length - 1, h.files[0].text.split(`*${STOP}*`).length - 1]; };
  // the drawer is shut and opened while the reply runs: that stores what is there so far, and then the page is loaded again
  let stored;
  const store = new Map(), h = open({ store, answer: () => [part({ reasoning_content: "hmm" }), part({ content: "half a rep" }), part({ content: "ly, whole" }), part({}, "stop")],
    read: n => { if (n === 3) { h.ctx.BTChat.toggle(); h.ctx.BTChat.toggle(); stored = store.get("basalt.chat"); } } });
  await h.say("write");
  assert.equal(JSON.parse(stored).msgs[1].content, "half a rep");
  assert.deepEqual(load(JSON.parse(stored).msgs[1]), [1, 1], "half a reply");
  assert.deepEqual(load(h.msgs()[1]), [0, 0], "a reply that ran to its end, from a server that sends no figures");
  assert.ok(!h.text().includes(STOP));
  const m = { role: "assistant", content: "", reasoning: "", stats: null };
  assert.deepEqual(load({ ...m, reasoning: "hm" }), [1, 1], "nothing but thinking so far");
  assert.deepEqual(load(m), [1, 1], "nothing at all so far");
  assert.deepEqual(load({ ...m, content: "half", stopped: true }), [1, 1], "stopped by hand: said once");
  assert.deepEqual(load({ ...m, content: "half", error: "Failed: gone" }), [0, 0], "a reply that failed says that instead");
}

/* ---- the focus stays on the control that was pressed ---- */
{
  const code = "```\none\n```\n\n[a](https://a.io)\n\n```\ntwo\n```";
  const call = { id: "c", type: "function", function: { name: "read_doc", arguments: '{"path":"running.md"}' } };
  const h = open({ msgs: [{ role: "user", content: "q" }, { role: "assistant", content: code, reasoning: "hmm", stats: { tokens: 1 } },
    { role: "user", content: "q2" }, { role: "assistant", content: "", tool_calls: [call], stats: { tokens: 1 } }, { role: "tool", tool_call_id: "c", content: "page" },
    { role: "assistant", content: "done", stats: { tokens: 1 } }] });
  const press = sel => { const b = h.$(sel); b.focus(); b.click(); h.draw(); return b; };
  const at = () => h.document.activeElement;
  for (const [sel, open] of [['[data-th="1"]', true], ['[data-th="1"]', false], ['[data-wk="3"]', true], ['[data-tl="4"]', true], ['[data-tl="4"]', false]]) {
    const old = press(sel);
    assert.ok(at() !== old && at() === h.$(sel), `${sel}: the same control of the new row holds the focus`);
    assert.equal(at().getAttribute("aria-expanded"), String(open));
    assert.deepEqual({ ...h.document.how }, { preventScroll: true });
  }
  // a turn redrawn under a focused Copy button or link gives it back to the one in the same place
  const redraw = () => { h.msgs()[1].stats = { tokens: h.msgs()[1].stats.tokens + 1 }; h.ctx.BTChat.toggle(); h.ctx.BTChat.toggle(); h.draw(); };
  const second = h.root.querySelectorAll("[data-copy]")[1];
  second.focus(); redraw();
  assert.ok(at() !== second && at() === h.root.querySelectorAll("[data-copy]")[1]);
  h.$("a").focus(); redraw();
  assert.ok(at() === h.$("a"));
  // a focus outside the turn is left where it is
  h.$("textarea").focus(); redraw();
  assert.ok(at() === h.$("textarea"));
  // Apply on a card becomes the mark that it was applied
  const c = open({ msgs: [{ role: "user", content: "q" }, { role: "assistant", content: "", tool_calls: [call], stats: { tokens: 1 } },
    { role: "tool", tool_call_id: "c", content: "x", card: { state: "open", p: { op: "set", block: "engine", name: "engine", changes: [{ key: "gpu", from: 0, to: 1 }], notes: [], paste: "" } } },
    { role: "assistant", content: "ok", stats: { tokens: 1 } }] });
  c.$('[data-cs="2"]').focus();
  c.ctx.BTChat.applied(c.msgs()[2], "b.json"); c.draw();
  assert.ok(c.document.activeElement === c.$('[data-cf="2"]') && !c.$("[data-cs]"));
}

/* ---- the open menu of models keeps its focus when a model's state changes under it ---- */
{
  const model = (id, asleep) => ({ id, asleep, status: { value: "loaded" }, parked_mib: null });
  const bar = { models: [model("m", false), model("n", false)] };
  const h = open({ bar });
  h.$("[data-pick]").click();
  h.$('[data-pm="n"]').focus();
  bar.models = [model("m", false), model("n", true)];
  h.ctx.BTChat.sync();
  assert.ok(h.$('[data-pm="n"]').getAttribute("aria-label") && h.document.activeElement === h.$('[data-pm="n"]'));
}

/* ---- Salty's search: a long question does not make an address the server refuses ---- */
{
  const ask = async (question, query = "context") => {
    const h = open({ msgs: [], salty: true, answer: b => b.messages.at(-1).role === "tool" ? [part({ content: "ok" }), part({}, "stop")]
      : [part({ tool_calls: [{ index: 0, id: "c", function: { name: "search_docs", arguments: JSON.stringify({ query }) } }] }), part({}, "tool_calls")] });
    await h.say(question);
    const url = h.urls.find(u => u.startsWith("api/docs/search?q=") && !u.endsWith("=basalt"));
    assert.ok(url, h.msgs().map(m => m.content.slice(0, 80)).join(" | "));
    return { url, q: decodeURIComponent(url.split("q=")[1]) };
  };
  assert.equal((await ask("How long can a context be?")).q, "context How long can a context be?", "a short question goes whole");
  for (const long of ["word ".repeat(20000), "질문 ".repeat(33333), "x" + "😀".repeat(50000)]) {
    const { url, q } = await ask(long);
    assert.ok(url.length < 8000, `${url.length} bytes`);
    assert.ok(q.startsWith("context ") && long.startsWith(q.slice(8)) && [...q.slice(8)].length > 490, "the start of the question, whole characters");
  }
  assert.ok((await ask("word ".repeat(20000), "질".repeat(60000))).url.length < 12000, "a runaway query of the model's is cut too");
}

/* ---- Save: the chat as a file, with the model that wrote each reply; off while there is nothing to save or a reply is under way ---- */
{
  let during;
  // the server's own state as test_web_node.py hands it over: its build is what the engine's --version prints, and that is Basalt's
  // number. Without it the number from where the engine has it, CMakeLists.txt
  const bar = process.argv[2] ? JSON.parse(process.argv[2])
    : { build: { version: /^project\(basalt VERSION ([\d.]+)/m.exec(fs.readFileSync(path.join(__dirname, "../../CMakeLists.txt"), "utf8"))[1], commit: "abc" } };
  assert.match(bar.build.version, /^\d+\.\d+/);
  const card = { state: "saved", p: { op: "set", block: "engine", name: "engine", changes: [{ key: "gpu", from: 0, to: 1 }, { key: "kv", from: "fp8", to: null }], notes: [], paste: "" } };
  const h = open({ bar, answer: () => { during = h.$("[data-save]").disabled; return [part({ content: "```\nhalf" }), part({}, "length")]; } });
  assert.equal(h.$("[data-save]").disabled, true, "an empty chat");
  await h.say("private words");
  assert.deepEqual([during, h.$("[data-save]").disabled], [true, false]);
  h.$("[data-save]").click();
  assert.equal(h.files.length, 1);
  const { name, text } = h.files[0];
  assert.match(name, /^emerald-chat-\d{4}-\d\d-\d\d-\d{4}\.md$/);
  assert.ok(text.startsWith(`# Chat\n\nEmerald (Basalt ${bar.build.version}) · \`m\` · `) && text.endsWith(`## User\n\nprivate words\n\n## Assistant\n\n\`\`\`\nhalf\n\`\`\`\n\n*${CUT}*\n`), text);
  const again = open({ store: h.store, bar });
  assert.equal(again.$("[data-save]").disabled, false, "after a reload");
  again.$("[data-save]").click();
  assert.equal(again.files[0].text.replace(/· [^·]*$/m, ""), text.replace(/· [^·]*$/m, ""), "the same file, the model of the reply included");
  again.$("[data-new]").click();
  assert.equal(again.$("[data-save]").disabled, true, "a new chat is empty");
  // Salty's rounds: a line each, the change he suggested with what became of it, never a result's text
  const call = (id, name, args) => ({ id, type: "function", function: { name, arguments: JSON.stringify(args) } });
  const s = open({ msgs: [{ role: "user", content: "q" }, { role: "assistant", content: "", stats: { tokens: 1 }, tool_calls: [call("a", "live_state", {}), call("b", "read_doc", { path: "running.md", section: "Start" }), call("c", "search_docs", { query: "x" }), call("d", "suggest_config", { target: "engine" })] },
    { role: "tool", tool_call_id: "a", content: "RESULT" }, { role: "tool", tool_call_id: "b", content: "RESULT" }, { role: "tool", tool_call_id: "c", content: "Error: RESULT" }, { role: "tool", tool_call_id: "d", content: "RESULT", card },
    { role: "assistant", content: "ok", stats: { tokens: 1 } }] });
  s.$("[data-save]").click();
  assert.ok(s.files[0].text.endsWith('## Assistant\n\n`Live state`\n\n`Read: docs/running.md · Start`\n\n`Search docs: x (error)`\n\n`Suggest a change: Engine: gpu 1, kv - (Applied)`\n\nok\n'), s.files[0].text);
}

/* ---- a very long word: Edge takes minutes to lay out a kerned one, so its bubble and the field go without kerning ---- */
{
  const words = "word ".repeat(400) + "x".repeat(900), word = "x".repeat(5000);
  const h = open({ msgs: [{ role: "user", content: words }, { role: "assistant", content: "질문".repeat(2000), stats: { tokens: 1 } }, { role: "user", content: `see ${word}` },
    { role: "assistant", content: `a\n\n${word}`, stats: { tokens: 1 } }] });
  assert.deepEqual(h.root.querySelectorAll(".bb").map(b => b.classList.contains("nk")), [false, false, true, true], "only where a word is that long");
  const field = text => { h.$("textarea").value = text; for (const fn of h.$("textarea").on.input) fn(); return h.$("textarea").classList.contains("nk"); };
  assert.deepEqual([field(word), field(words)], [true, false]);
  // every key pressed looks for one in the whole field: no time to speak of, also where every line is long (a table, base64)
  const wide = `${"x".repeat(999)}\n`.repeat(1000);
  const took = Math.min(...[1, 2, 3].map(() => { const t0 = performance.now(); assert.equal(field(wide), false); return performance.now() - t0; }));
  assert.ok(took < 200, `a key pressed beside 1 MB with long lines: ${Math.round(took)} ms`);
}
console.log("ok");
})().catch(e => { console.error(e); process.exit(1); });
