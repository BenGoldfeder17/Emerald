// The long pages: marks the part being read in the list "On this page", and closes the bar of the narrow window.
// Without it the links work all the same.
const bar = document.querySelector(".tocbar"), here = bar.querySelector("[data-here]");
const links = [...document.querySelectorAll(".toc a, .tocbar__links a")];

const seen = new IntersectionObserver((entries) => {
  for (const { isIntersecting, target } of entries) {
    if (!isIntersecting) continue;
    for (const a of links) a.hash === `#${target.id}` ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current");
    here.textContent = links.find((a) => a.hash === `#${target.id}`).textContent;
  }
}, { rootMargin: "-25% 0px -74% 0px" });
for (const id of new Set(links.map((a) => a.hash.slice(1)))) seen.observe(document.getElementById(id));

// The bar's list closes when a link in it is used, with Escape, and with a click elsewhere.
bar.addEventListener("click", (e) => { if (e.target.closest("a")) bar.open = false; });
bar.addEventListener("keydown", (e) => { if (e.key === "Escape" && bar.open) { bar.open = false; bar.querySelector("summary").focus(); } });
document.addEventListener("click", (e) => { if (!bar.contains(e.target)) bar.open = false; });
