"use strict";
/* The shell: one page, two views. "/" is the Console and "/api-monitor" is Requests; the server sends this page for both, and a click on
   the top bar's nav (history.pushState) or Back/Forward (popstate) switches the view without a reload, so the top bar, the chat drawer
   (a reply mid-stream included), Share, Bench and the lock screen are made once and keep their state.
   A view (app.js, monitor.js) registers as BTViews[name] = { start, stop, state?, unlocked? }. start() runs when it is shown and stop()
   when it is hidden: its polling, streams, timers and key handlers live between the two. The one state stream belongs to the shell;
   it hands each state to the view on screen. */
const BTShell = (function () {
  const VIEWS = { console: { path: "./", title: () => "Basalt" }, requests: { path: "api-monitor", title: () => BTI18N.t("static.monitor.basaltRequests") } };
  const parts = name => [document.getElementById("view-" + name), document.getElementById("foot-" + name)];
  let current = null, connect = null;

  // the view a URL path names: "/api-monitor" with or without a trailing slash, anything else is the Console
  function viewOf(pathname) { return /(^|\/)api-monitor\/?$/.test(pathname) ? "requests" : "console"; }

  function show(name, focus) {
    if (name === current) return;
    const was = current && BTViews[current];
    if (was) was.stop();
    for (const other of Object.keys(VIEWS)) if (other !== name) parts(other).forEach(el => { el.hidden = true; });
    current = name;
    parts(name).forEach(el => { el.hidden = false; });     // shown first: a view measures itself in start()
    document.title = VIEWS[name].title();
    BTBar.setPage(name);
    BTViews[name].start();
    if (focus) parts(name)[0].focus({ preventScroll: true });
  }

  // a plain left click on a nav link switches in place; a modified click or a middle click opens a tab as it always did
  function onClick(e) {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const a = e.target.closest && e.target.closest("a[data-view]");
    if (!a || (a.target && a.target !== "_self")) return;
    e.preventDefault();
    go(a.dataset.view, a.href);
  }
  function go(name, href) {
    if (name !== current || href !== location.href) history.pushState(null, "", href);
    show(name, true);
  }

  // the engine's notice that the GPU's clock is probably stuck (engine.slow): a line under the top bar in both views, there until the
  // engine takes it back. It pushes the page and the chat drawer down by its height
  let times = 0;
  function slow() {
    const el = document.getElementById("slow"), text = times ? BTI18N.t("ui.slowClock", { n: times }) : "";
    if (el.textContent !== text) el.textContent = text;           // said once by a screen reader, not with every state
    el.hidden = !text;
    document.documentElement.style.setProperty("--slow", `${text ? el.offsetHeight : 0}px`);
  }
  function noticed(data) {
    const e = (data && data.engine) || {}, was = times;
    times = e.slow === "clock" && e.slow_times > 0 && (data.live || {}).state !== "unloaded" ? e.slow_times : 0;
    if (times || was !== times) slow();
  }

  // a language switch: the page title is the shell's; each view and the bar redraw themselves from their own subscriptions
  BTI18N.onChange(() => { if (current) document.title = VIEWS[current].title(); slow(); });

  function init() {
    BTBar.init(document.getElementById("top"), viewOf(location.pathname));
    BTLock.init(() => { connect(); if (BTViews[current].unlocked) BTViews[current].unlocked(); });
    connect = BTBar.follow(data => {
      noticed(data);
      const v = BTViews[current];
      if (v && v.state) v.state(data);
      if (typeof BTChat !== "undefined" && BTChat) BTChat.sync();     // the drawer names the model it sends to
    });
    document.addEventListener("click", onClick);
    window.addEventListener("resize", slow);
    window.addEventListener("popstate", () => show(viewOf(location.pathname), true));
    show(viewOf(location.pathname), false);
  }
  return { init, viewOf, show, go, current: () => current };
})();
BTShell.init();
