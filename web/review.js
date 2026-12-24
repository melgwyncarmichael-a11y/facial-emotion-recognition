"use strict";
const main = document.getElementById("review");
let items = [], at = 0;

async function call(path, options) {
  const r = await fetch(path, options);
  if (!r.ok) throw new Error();
  return r.json();
}
function draw(problem = "") {
  const done = items.filter((i) => i.answer).length;
  if (!items.length || at >= items.length) {
    const doubtful = items.filter((i) => i.answer === "doubtful").length;
    main.innerHTML = items.length
      ? `<h1>All ${items.length} checked</h1><p class="lead" style="margin:16px auto">You marked ${doubtful} as doubtful.</p><p><a href="/#dataset">See it on the dashboard</a></p>`
      : `<h1>No dataset yet</h1><p class="lead" style="margin:16px auto">The label check opens once your dataset has been loaded.</p>`;
    return;
  }
  main.innerHTML = `<p class="muted">Picture ${at + 1} of ${items.length}. ${done} checked.</p>
    <h1>Does this face look ${{ happy: "happy", sad: "sad", surprise: "surprised", neutral: "neutral" }[items[at].emotion]}?</h1>
    <img src="/api/review/${at}/image" alt="Training picture ${at + 1}">
    <div class="choices"><button class="main" data-answer="ok">Looks right</button><button data-answer="doubtful">Doubtful</button></div>
    <p class="muted">Or press the right arrow for “Looks right” and the left arrow for “Doubtful”.</p>
    ${at ? '<p><a href="#" id="back">Go back one</a></p>' : ""}<p role="alert">${problem}</p>`;
  main.querySelectorAll("[data-answer]").forEach((b) => b.addEventListener("click", () => answer(b.dataset.answer)));
  document.getElementById("back")?.addEventListener("click", (e) => { e.preventDefault(); at--; draw(); });
}
let saving = false;
async function answer(value) {
  if (saving || at >= items.length) return;
  saving = true;
  try {
    await call(`/api/review/${at}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ answer: value }) });
    items[at].answer = value;
    at++;
    draw();
  } catch {
    draw("That answer was not saved. Check that the dashboard is still running, then try again.");
  }
  saving = false;
}
addEventListener("keydown", (e) => {
  if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "ArrowRight") answer("ok");
  if (e.key === "ArrowLeft") answer("doubtful");
});
call("/api/review").then((r) => {
  items = r.items;
  const next = items.findIndex((i) => !i.answer);
  at = next < 0 ? items.length : next;
  draw();
}).catch(() => { main.innerHTML = "<h1>The label check could not load</h1><p>Open the dashboard again with the launcher.</p>"; });
