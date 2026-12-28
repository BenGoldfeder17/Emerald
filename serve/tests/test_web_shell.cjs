"use strict";
/* The shell: the URL-to-view map, a view's start and stop on every switch, nav clicks, Back/Forward, title, focus and the nav marking. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8");

function boot(url) {
  const log = [], listeners = {}, els = {};
  const mkEl = id => ({ id, hidden: id.startsWith("view-requests") || id.startsWith("foot-requests"), focused: 0, focus() { this.focused++; log.push("focus " + id); } });
  const loc = { href: "", pathname: "" };
  const setUrl = u => { const x = new URL(u, "http://h/"); loc.href = x.href; loc.pathname = x.pathname; };
  setUrl(url);
  const doc = {
    documentElement: { style: { setProperty(k, v) { this[k] = v; } } },
    title: "", getElementById: id => els[id] || (els[id] = mkEl(id)),
    addEventListener: (t, f) => { listeners[t] = f; },
  };
  const count = () => ({ console: { start: 0, stop: 0 }, requests: { start: 0, stop: 0 } });
  const n = count();
  const view = name => ({ start() { n[name].start++; log.push("start " + name); }, stop() { n[name].stop++; log.push("stop " + name); } });
  const ctx = {
    document: doc, location: loc, console,
    history: { pushState(_s, _t, href) { setUrl(href); log.push("push " + loc.pathname); } },
    window: { addEventListener: (t, f) => { listeners[t] = f; } },
    BTViews: { console: view("console"), requests: view("requests") },
    BTI18N: { t: k => k === "static.monitor.basaltRequests" ? "Basalt requests" : k, onChange(fn) { ctx.onLang = fn; } },
    BTBar: { page: null, init(_el, p) { this.page = p; log.push("bar " + p); }, setPage(p) { this.page = p; }, follow(cb) { ctx.onState = cb; return () => log.push("reconnect"); } },
    BTLock: { init(cb) { ctx.onKey = cb; } },
  };
  vm.runInNewContext(web("shell.js") + "\nglobalThis.BTShell = BTShell;", ctx);
  const click = (name, mods = {}) => {
    const a = { dataset: { view: name }, href: new URL(name === "requests" ? "api-monitor" : "./", loc.href).href };
    const e = { defaultPrevented: false, button: 0, target: { closest: () => a }, preventDefault() { this.defaultPrevented = true; }, ...mods };
    listeners.click(e);
    return e;
  };
  return { ctx, log, n, els, doc, loc, listeners, click, setUrl };
}

// the URL to view map: both pages, the trailing slash, anything else is the Console
const { BTShell } = boot("/").ctx;
for (const [p, v] of [["/", "console"], ["/api-monitor", "requests"], ["/api-monitor/", "requests"], ["/proxy/api-monitor", "requests"], ["/other", "console"], ["/api-monitor-x", "console"]])
  assert.equal(BTShell.viewOf(p), v, p);

// a cold load of each URL starts exactly its view and hides the other
for (const [url, shown, hidden] of [["/", "console", "requests"], ["/api-monitor", "requests", "console"]]) {
  const t = boot(url);
  assert.equal(t.n[shown].start, 1); assert.equal(t.n[hidden].start, 0);
  assert.equal(t.els["view-" + shown].hidden, false); assert.equal(t.els["foot-" + shown].hidden, false);
  assert.equal(t.els["view-" + hidden].hidden, true); assert.equal(t.els["foot-" + hidden].hidden, true);
  assert.equal(t.ctx.BTBar.page, shown);
  assert.equal(t.doc.title, shown === "console" ? "Basalt" : "Basalt requests");
  assert.equal(t.els["view-" + shown].focused, 0, "a cold load leaves focus alone");
}

// Console -> Requests -> Console by nav clicks: no reload, one start per show, one stop per hide, focus on the view
{
  const t = boot("/");
  const e = t.click("requests");
  assert.ok(e.defaultPrevented);
  assert.equal(t.loc.pathname, "/api-monitor");
  assert.deepEqual([t.n.console.stop, t.n.requests.start, t.n.requests.stop], [1, 1, 0]);
  assert.equal(t.doc.title, "Basalt requests");
  assert.equal(t.ctx.BTBar.page, "requests");
  assert.equal(t.els["view-requests"].focused, 1);
  assert.equal(t.els["view-console"].hidden, true); assert.equal(t.els["view-requests"].hidden, false);
  t.click("console");
  assert.equal(t.loc.pathname, "/");
  assert.deepEqual([t.n.console.start, t.n.console.stop, t.n.requests.start, t.n.requests.stop], [2, 1, 1, 1]);
  assert.equal(t.doc.title, "Basalt");
  assert.equal(t.els["view-console"].focused, 1);
  // a click on the current view's own link neither pushes nor restarts
  const pushes = t.log.filter(x => x.startsWith("push")).length;
  t.click("console");
  assert.equal(t.log.filter(x => x.startsWith("push")).length, pushes);
  assert.deepEqual([t.n.console.start, t.n.console.stop], [2, 1]);

  // Back and Forward: popstate follows the URL
  t.setUrl("/api-monitor"); t.listeners.popstate();
  assert.deepEqual([t.n.requests.start, t.n.console.stop], [2, 2]);
  assert.equal(t.doc.title, "Basalt requests");
  t.listeners.popstate();                                  // the same URL again: nothing changes
  assert.equal(t.n.requests.start, 2);
  t.setUrl("/"); t.listeners.popstate();
  assert.deepEqual([t.n.console.start, t.n.requests.stop], [3, 2]);

  // at every moment at most one view is running
  for (const name of ["console", "requests"]) assert.ok(t.n[name].start - t.n[name].stop <= 1);
  assert.equal(t.n.console.start - t.n.console.stop + t.n.requests.start - t.n.requests.stop, 1);
}

// modified clicks and other buttons are left to the browser
{
  const t = boot("/");
  for (const mods of [{ ctrlKey: true }, { metaKey: true }, { shiftKey: true }, { altKey: true }, { button: 1 }]) {
    const e = t.click("requests", mods);
    assert.ok(!e.defaultPrevented, JSON.stringify(mods));
  }
  assert.equal(t.n.requests.start, 0); assert.equal(t.loc.pathname, "/");
}

// the state stream is the shell's: it reaches only the view on screen; a key reconnects it and wakes the view
{
  const t = boot("/");
  const seen = [];
  t.ctx.BTViews.console.state = d => seen.push(d);
  t.ctx.BTViews.console.unlocked = () => seen.push("unlocked");
  t.ctx.onState({ a: 1 }); t.ctx.onState(null);
  t.ctx.onKey("k");
  assert.deepEqual(JSON.parse(JSON.stringify(seen)), [{ a: 1 }, null, "unlocked"]);
  assert.ok(t.log.includes("reconnect"));
  t.click("requests");
  t.ctx.onState({ a: 2 });                                  // the Requests view has no state(): nothing throws
  assert.equal(seen.length, 3);
}

// both real views register with the calls the shell makes
for (const [file, name] of [["app.js", "console"], ["monitor.js", "requests"]]) {
  const src = web(file);
  assert.ok(src.includes(`(globalThis.BTViews ??= {}).${name} = (() => {`), `${file} registers as ${name}`);
  assert.ok(/\r?\nreturn \{ start, stop[^}]*\};\r?\n\}\)\(\);\s*$/.test(src), `${file} returns start and stop`);
}
// the shell page serves both views, each with its footer, the top bar and the shell script last
{
  const html = web("index.html");
  for (const id of ["view-console", "foot-console", "view-requests", "foot-requests"]) assert.ok(html.includes(`id="${id}"`), id);
  assert.ok(html.indexOf("web/shell.js") > html.indexOf("web/monitor.js") && html.indexOf("web/monitor.js") > html.indexOf("web/app.js"));
  const ids = [...html.matchAll(/ id="([^"]+)"/g)].map(m => m[1]);
  assert.deepEqual(ids.filter((x, i) => ids.indexOf(x) !== i), [], "element ids are unique across both views");
  const bar = web("topbar.js");
  assert.ok(bar.indexOf('data-act="config"') > 0 && bar.indexOf('data-act="config"') < bar.indexOf('menu("more"'), "the cogwheel stands before the menu");
  assert.ok(!/morePop[^]*?data-act="config"[^]*?function sharePop/.test(bar), "and the menu has no entry of its own for the config");
  assert.ok(bar.includes('data-view="console"') && bar.includes('data-view="requests"'));
}
// the engine says that the GPU's clock is probably stuck: one line under the top bar in either view, with room for it above the chat
// drawer, until the engine takes it back, is unloaded or cannot be reached
{
  const b = boot("/"), line = () => b.els.slow, at = () => b.doc.documentElement.style["--slow"];
  b.ctx.BTI18N.t = (k, p) => p ? `${k} ${p.n}` : k;
  const on = { live: { state: "idle" }, engine: { slow: "clock", slow_times: 9 } };
  b.ctx.onState({ live: { state: "idle" }, engine: {} });
  assert.ok(!line() && !at(), "nothing was said, nothing is drawn");
  b.doc.getElementById("slow").offsetHeight = 42;
  for (const off of [{ ...on, engine: { slow: "none", slow_times: 9 } }, { ...on, engine: {} }, { ...on, engine: { slow: "later", slow_times: 2 } }, { ...on, engine: { slow: "clock" } },
    { ...on, live: { state: "unloaded" } }, {}, null]) {
    b.ctx.onState(on);
    assert.deepEqual([line().hidden, line().textContent, at()], [false, "ui.slowClock 9", "42px"]);
    b.ctx.onState(off);
    assert.deepEqual([line().hidden, line().textContent, at()], [true, "", "0px"], JSON.stringify(off));
  }
  b.ctx.onState(on);
  b.click("requests");
  assert.equal(line().hidden, false, "the Requests page has it too");
  line().offsetHeight = 60; b.listeners.resize();
  assert.equal(at(), "60px", "a narrower window: more lines");
  b.ctx.BTI18N.t = (k, p) => p ? `otra ${p.n}` : k;
  b.ctx.onLang("es");
  assert.equal(line().textContent, "otra 9");
  assert.ok(/<p class="slow" id="slow" role="status" hidden><\/p>/.test(web("index.html")) && web("app.css").includes("calc(var(--bar) + var(--slow, 0px))"));
}
// a language switch re-titles the page in place
{
  const b = boot("/api-monitor");
  b.ctx.BTI18N.t = k => (k === "static.monitor.basaltRequests" ? "Solicitudes de Basalt" : k);
  b.ctx.onLang("es");
  assert.equal(b.doc.title, "Solicitudes de Basalt");
}

console.log("Web shell: passed");
