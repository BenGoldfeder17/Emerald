"use strict";
/* Hidden tabs let go of their streams: a browser allows six connections per address over all tabs, and each console tab holds two
   endless ones. stream() (topbar.js) with a stand-in document, clock and fetch. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8");
const flush = async () => { for (let i = 0; i < 30; i++) await null; };

function boot({ hidden = false, chat } = {}) {
  const docOn = {}, winOn = {}, requests = [], states = [], timers = new Map();
  let now = 0, ids = 0, code = 200;
  const doc = { hidden, addEventListener: (t, f) => { (docOn[t] ||= []).push(f); } };
  const ctx = {
    document: doc, console, AbortController, TextDecoder,
    window: { addEventListener: (t, f) => { (winOn[t] ||= []).push(f); } },
    setTimeout: (fn, ms = 0) => { timers.set(++ids, { fn, at: now + ms }); return ids; },
    clearTimeout: id => { timers.delete(id); },
    createLogParser: () => () => {},
    BTI18N: { t: k => k, onChange() {} },
    fetch: (url, { signal }) => {
      const q = { url, signal };
      requests.push(q);
      if (code !== 200) return Promise.resolve({ ok: false, status: code, json: () => Promise.resolve({ error: { type: "forbidden" } }) });
      const read = () => new Promise((_res, rej) => {
        const gone = () => rej(Object.assign(new Error("aborted"), { name: "AbortError" }));
        q.drop = () => rej(new Error("connection lost"));
        signal.addEventListener("abort", gone);
      });
      return Promise.resolve({ ok: true, status: 200, body: { getReader: () => ({ read, cancel: () => Promise.resolve(), releaseLock() {} }) } });
    },
  };
  if (chat) ctx.BTChat = chat;
  vm.runInNewContext(web("topbar.js") + "\nglobalThis.stream = stream; globalThis.BTBar = BTBar;", ctx);
  // run the clock forward, firing what comes due in order
  const pass = async ms => {
    const end = now + ms;
    for (;;) {
      await flush();
      const due = [...timers].filter(([, x]) => x.at <= end).sort((a, b) => a[1].at - b[1].at)[0];
      if (!due) break;
      timers.delete(due[0]); now = due[1].at; due[1].fn();
    }
    now = end;
    await flush();
  };
  const show = async v => { doc.hidden = !v; (docOn.visibilitychange || []).forEach(f => f()); await flush(); };
  const win = async t => { (winOn[t] || []).forEach(f => f()); await flush(); };
  const open = () => requests.filter(q => !q.signal.aborted).length;
  const plain = (keep) => ctx.stream(() => "api/x", () => {}, s => states.push(s), () => "", keep);
  return { ctx, doc, requests, states, pass, show, win, open, plain, refuse: c => { code = c; } };
}

async function main() {
  // hidden past the delay: the connection is cancelled; shown again: a new one
  {
    const t = boot(); t.plain()(); await flush();
    assert.equal(t.requests.length, 1);
    await t.show(false);
    await t.pass(2000);
    assert.equal(t.open(), 1, "a short look elsewhere keeps the connection");
    await t.pass(8000);
    assert.equal(t.open(), 0, "a tab hidden for 10 s holds no connection");
    assert.equal(t.requests.length, 1, "and does not ask again while hidden");
    await t.pass(60000);
    assert.equal(t.requests.length, 1);
    await t.show(true);
    assert.equal(t.requests.length, 2);
    assert.equal(t.open(), 1);
    // and again the next time
    await t.show(false); await t.pass(10000);
    assert.equal(t.open(), 0);
    await t.show(true);
    assert.equal(t.open(), 1);
  }
  // hidden and visible within the delay: the same connection, and no timer left that ends it later
  {
    const t = boot(); t.plain()(); await flush();
    await t.show(false); await t.pass(1000); await t.show(true);
    await t.pass(60000);
    assert.equal(t.requests.length, 1);
    assert.equal(t.open(), 1);
  }
  // opened in a background tab: nothing until it is first shown
  {
    const t = boot({ hidden: true }); t.plain()(); await flush();
    await t.pass(60000);
    assert.equal(t.requests.length, 0);
    await t.show(true);
    assert.equal(t.requests.length, 1);
  }
  // opened while the tab is away (a key accepted, a view switched): owed, not opened
  {
    const t = boot(); const open = t.plain(); open(); await flush();
    await t.show(false); await t.pass(10000);
    open(); await flush();
    assert.equal(t.requests.length, 1);
    await t.show(true);
    assert.equal(t.requests.length, 2);
  }
  // stopped stays closed, whether stopped before or while hidden; open() afterwards works
  {
    const t = boot(); const open = t.plain(); open(); await flush();
    open.stop();
    await t.show(false); await t.pass(10000); await t.show(true);
    assert.equal(t.requests.length, 1);
    open(); await flush();
    await t.show(false); await t.pass(10000); open.stop(); await t.show(true);
    assert.equal(t.requests.length, 2);
    assert.equal(t.open(), 0);
    open(); await flush();
    assert.equal(t.open(), 1);
  }
  // a page that was left (pagehide) is not reopened by becoming visible; pageshow brings it back
  {
    const t = boot(); t.plain()(); await flush();
    await t.win("pagehide"); await t.show(false); await t.pass(10000);
    await t.show(true);
    assert.equal(t.requests.length, 1);
    await t.win("pageshow");
    assert.equal(t.requests.length, 2);
    assert.equal(t.open(), 1);
  }
  // a broken connection waiting for its retry is let go too, and picked up on return
  {
    const t = boot(); t.plain()(); await flush();
    await t.show(false);
    t.requests[0].drop(); await t.pass(60000);
    const asked = t.requests.length;
    await t.pass(60000);
    assert.equal(t.requests.length, asked, "no retries from a tab that is away");
    await t.show(true);
    assert.equal(t.requests.length, asked + 1);
  }
  // a refused or locked stream stays as it is: showing the tab does not ask again
  for (const [code, state] of [[403, "refused"], [401, "locked"]]) {
    const t = boot(); t.refuse(code); t.plain()(); await flush();
    assert.equal(t.states.at(-1), state);
    await t.show(false); await t.pass(10000); await t.show(true);
    assert.equal(t.requests.length, 1, state);
  }
  // while `keep` says so the connection stays; it goes a delay after keep ends
  {
    let busy = true;
    const t = boot(); t.plain(() => busy)(); await flush();
    await t.show(false); await t.pass(60000);
    assert.equal(t.open(), 1);
    busy = false; await t.pass(10000);
    assert.equal(t.open(), 0);
    await t.show(true);
    assert.equal(t.requests.length, 2);
  }
  // the shell's state stream is kept while this tab's chat writes a reply (Salty's live_state reads its last frame)
  {
    let busy = true;
    const t = boot({ chat: { busy: () => busy } });
    t.ctx.BTLock = { key: () => "", show() {}, hide() {} };
    t.ctx.BTBar.follow(() => {}); await flush();
    assert.equal(t.requests[0].url, "api/state/stream");
    await t.show(false); await t.pass(30000);
    assert.equal(t.open(), 1, "kept while the reply is written");
    busy = false; await t.pass(10000);
    assert.equal(t.open(), 0);
  }
  console.log("Web stream tabs: passed");
}
main().catch(e => { console.error(e); process.exit(1); });
