"use strict";
/* The model menu where the server refuses this device its controls (no API key, `network-control` off): the state says so, the icons
   are off and a line under the models says why; a refusal the page did not expect is said in its own language too. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8");
const flush = async () => { for (let i = 0; i < 30; i++) await null; };
const words = code => { const c = { window: {} }; vm.runInNewContext(web(`i18n-${code}.js`), c); return c.window.BASALT_LOCALES[code].strings; };

function boot(code = "en") {
  const posts = [], on = {}, strings = words(code);
  let answer = { ok: true, status: 200, json: async () => ({}) };
  const top = { innerHTML: "", addEventListener: (t, f) => { on[t] = f; }, contains: () => false, querySelector: () => null, querySelectorAll: () => [] };
  const ctx = {
    console, Date, setTimeout: () => 1, clearTimeout() {}, location: { host: "box:8080" }, navigator: {},
    document: { addEventListener() {}, activeElement: null }, window: { addEventListener() {} }, CSS: { escape: s => s },
    BTLock: { key: () => "", show() {}, hide() {} },
    BTI18N: { t: k => strings[k] || k, onChange() {}, names: { en: "English" }, lang: code },
    fetch: async (url, opts) => { posts.push([url, JSON.parse(opts.body).model]); return answer; },
  };
  vm.runInNewContext(web("topbar.js") + "\nglobalThis.BTBar = BTBar;", ctx);
  ctx.BTBar.init(top, "console");
  // a click as the bar gets it; an icon that is off keeps its place and does nothing
  const click = (data, off = false) => on.click({ target: { closest: () => ({ dataset: data, disabled: false, getAttribute: k => k === "aria-disabled" && off ? "true" : null }) } });
  const icons = () => [...top.innerHTML.matchAll(/<button type="button" class="ib[^>]*>/g)].map(m => ({ act: /data-act="(\w+)"/.exec(m[0])[1], off: m[0].includes("aria-disabled"), title: /title="([^"]*)"/.exec(m[0])[1] }));
  return { bar: ctx.BTBar, top, posts, click, icons, strings, refuse: (status, error) => { answer = { ok: false, status, json: async () => ({ error }) }; } };
}

const state = extra => ({ live: { state: "idle", queued: 0 }, engine: { model: "A" },
  models: [{ id: "A", status: { value: "loaded" }, asleep: false }, { id: "B", status: { value: "unloaded" } }, { id: "C", status: { value: "loaded" }, asleep: true }], ...extra });
const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
const refused = { type: "forbidden", code: "network-control", message: "the server's own words" };

(async () => {
  // refused by the state: no icon can be clicked, each says why, and so does one line that a finger can read
  for (const code of ["en", "fr", "ar"]) {
    const t = boot(code), why = esc(t.strings["ui.controlsClosed"]);
    t.bar.update(state({ controls: false }));
    assert.equal(t.bar.closed(), true);
    t.click({ dd: "model" });
    assert.deepEqual(t.icons().map(i => i.act), ["unrow", "rsleep", "rload", "rsleep", "unrow", "rwake"], "the icons still show each model's state");
    for (const i of t.icons()) { assert.equal(i.off, true, i.act); assert.equal(i.title, why); }
    assert.equal(t.top.innerHTML.split(`<p class="shut">${why}</p>`).length, 2, "one line under the models");
    t.click({ act: "unrow", id: "A" }, true);
    await flush();
    assert.deepEqual(t.posts, []);
    // the next state without the word: the setting was switched on and the server restarted
    t.bar.update(state());
    assert.equal(t.bar.closed(), false);
    assert.ok(!t.top.innerHTML.includes('class="shut"') && !t.top.innerHTML.includes(why));
    assert.deepEqual(t.icons().map(i => i.off), [false, false, false, true, false, false]);
    t.click({ act: "unrow", id: "A" });
    await flush();
    assert.deepEqual(t.posts, [["v1/unload", "A"]]);
  }
  // nothing loaded (30 idle minutes end the model): the menu cannot load one here, and says what does
  for (const code of ["en", "fr", "ar"]) {
    const t = boot(code), why = esc(t.strings["ui.controlsClosed"]), chat = esc(t.strings["ui.chatLoads"]);
    const none = values => ({ models: values.map((value, i) => ({ id: `M${i}`, status: { value } })) });
    t.bar.update(state({ controls: false, ...none(["unloaded", "failed"]) }));
    t.click({ dd: "model" });
    assert.ok(t.top.innerHTML.includes(`<p class="shut">${why} ${chat}</p>`), t.top.innerHTML);
    for (const m of [{ controls: false }, { controls: false, ...none(["loading", "unloaded"]) }, { controls: false, ...none(["failed"]) }, none(["unloaded"])]) {
      t.bar.update(state(m));
      assert.ok(!t.top.innerHTML.includes(chat), JSON.stringify(m));
    }
  }
  // a refusal that the state did not announce: in the page's language, not the server's English for programs
  for (const code of ["en", "es", "zh"]) for (const act of ["v1/load", "v1/unload", "sleep", "wake"]) {
    const t = boot(code);
    t.bar.update(state());
    t.refuse(403, refused);
    t.bar.control(act, "A");
    await flush();
    assert.ok(t.bar.state().failed.text.endsWith(`: ${t.strings["ui.controlsClosed"]}`), t.bar.state().failed.text);
    assert.equal(t.bar.state().pending, null);
  }
  // any other refusal keeps the server's words: a proxy that changes the Host gets a 403 "forbidden" too, and the setting does not help there
  for (const [status, error] of [[403, { type: "forbidden", message: "web pages of http://emerald.home may not use this server without an API key" }], [403, { message: "only from the server's own page" }], [409, { type: "forbidden", message: "busy" }], [503, { message: "no room" }]]) {
    const t = boot();
    t.bar.update(state());
    t.refuse(status, error);
    t.bar.control("v1/load", "B");
    await flush();
    assert.equal(t.bar.state().failed.message, error.message);
  }
  // before the first state and while the server is away nothing is claimed
  const t = boot();
  assert.equal(t.bar.closed(), false);
  t.bar.update(null);
  assert.equal(t.bar.closed(), false);
  console.log("Web controls: passed");
})().catch(e => { console.error(e); process.exit(1); });
