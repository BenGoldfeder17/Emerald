// Starts the parts of the home page that need a script. Without it the page keeps its words, links, figures and code.
import { mountStone } from "./stone.js";
import { mountReplay } from "./replay.js";

mountStone(document.querySelector("[data-stone]"), document.querySelector("[data-stone-button]"));

const replay = document.querySelector("[data-replay]");
mountReplay(replay).then((play) => {
  // <a data-pair="model task model task"> goes to the replay and plays that pair.
  for (const link of document.querySelectorAll("[data-pair]")) link.addEventListener("click", () => play(link.dataset.pair.split(" ")));
}, () => {
  replay.classList.add("is-broken");
  for (const link of document.querySelectorAll("[data-pair]")) link.hidden = true;
});

// The picture of one pass plays once, when it is first seen. Its last state is what stands there without a script.
const pass = document.querySelector(".pass");
if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
  [...pass.children].forEach((block, k) => block.style.setProperty("--k", k));
  new IntersectionObserver(([e], watch) => { if (e.isIntersecting) { pass.classList.add("plays"); watch.disconnect(); } }, { threshold: 1 }).observe(pass);
}
