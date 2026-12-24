"use strict";
const main = document.getElementById("challenge"), aside = document.getElementById("aside");
const cap = (s) => s[0].toUpperCase() + s.slice(1);
let state, at = 0, started = false, saving = false;

async function call(path, options) {
  const r = await fetch("/api/challenge" + path, options);
  if (!r.ok) throw new Error();
  return r.json();
}

function draw(problem = "") {
  if (!state.ready) {
    main.innerHTML = `<div class="review"><h1>Not ready yet</h1><p class="lead">The test opens once the models have been trained.</p></div>`;
    return;
  }
  if (state.result) return outcome(state.result);
  aside.textContent = "These are dataset photos. Keep this page out of posts.";
  const done = state.answers.filter(Boolean).length;
  if (!started) {
    main.innerHTML = `<div class="review"><h1>Can you read a face better than the model?</h1>
      <div class="rules"><p>You will see ${state.total} small grey faces. Say whether each one is sad or neutral.</p>
      <p>The model gets the same pictures and the same two choices. You see no answers until the end.</p>
      <p>Your first finished try is the one that counts, so go with your gut.</p></div>
      <div class="choices"><button class="main" id="start">${done ? `Carry on from picture ${at + 1}` : "Start"}</button></div></div>`;
    document.getElementById("start").addEventListener("click", () => { started = true; draw(); });
    return;
  }
  main.innerHTML = `<div class="review"><p class="muted">Picture ${at + 1} of ${state.total}</p>
    <h1>Sad or neutral?</h1>
    <img src="/api/challenge/${at}/image" alt="Face ${at + 1}">
    <div class="choices"><button data-answer="sad">Sad</button><button data-answer="neutral">Neutral</button></div>
    <p class="muted">Or press S for sad and N for neutral.</p>
    ${at ? '<p><a href="#" id="back">Go back one</a></p>' : ""}<p role="alert">${problem}</p></div>`;
  main.querySelectorAll("[data-answer]").forEach((b) => b.addEventListener("click", () => answer(b.dataset.answer)));
  document.getElementById("back")?.addEventListener("click", (e) => { e.preventDefault(); at--; draw(); });
}

async function answer(value) {
  if (saving || !started || !state.ready || state.result) return;
  saving = true;
  try {
    await call("/" + at, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ answer: value }) });
    state.answers[at] = value;
    at++;
    if (at >= state.total) state = await call("");
    draw();
  } catch {
    at = Math.min(at, state.total - 1);
    draw("That answer was not saved. Check that the dashboard is still running, then try again.");
  }
  saving = false;
}

function outcome(r) {
  aside.textContent = "";
  const bar = (name, n, total, top) => `<div class="duel"><span class="who">${icon(name.toLowerCase())}${name}</span><span class="track"><span class="fill ${top ? "top" : ""}" style="width:${total ? 100 * n / total : 0}%"></span></span><b class="num">${n} of ${total}</b></div>`;
  const pair = (emotion, d) => `<div><h2 class="who">${drawn(emotion, { size: 44, fill: "#ffc21f", brows: false })}${cap(emotion)} faces</h2>${bar("You", d.you, d.total, true)}${bar("Model", d.model, d.total, false)}</div>`;
  const split = [["check", "Both right", r.both_right], ["you", "Only you right", r.only_you], ["model", "Only the model right", r.only_model], ["cross", "Both wrong", r.both_wrong]];
  const missed = r.rows.map((row, i) => ({ ...row, i })).filter((row) => row.you !== row.actual || row.model !== row.actual);
  main.innerHTML = `
  <section class="yellow hero"><div><h1>${r.title}</h1><p class="lead">${r.text}</p></div></section>
  <section class="columns">${pair("sad", r.by_emotion.sad)}${pair("neutral", r.by_emotion.neutral)}</section>
  <section class="band pale"><h2>Where you agreed and where you did not</h2>
    <div class="totals num quarters">${split.map(([mark, name, n]) => `<div><div class="mid who">${icon(mark, 32)}${n}</div>${name}</div>`).join("")}</div>
    <p class="muted">Same ${r.total} test pictures and the same two choices for both. “Right” means matching the dataset's label, which can be wrong too.</p></section>
  ${missed.length ? `<section class="band"><details id="faces"><summary>See the ${missed.length} faces that you or the model got wrong</summary>
    <p class="muted">These are dataset photos. Close this before taking a screenshot.</p><div class="misses"></div></details></section>` : ""}`;
  document.getElementById("faces")?.addEventListener("toggle", (e) => {
    const box = e.target.querySelector(".misses");
    if (!e.target.open || box.childElementCount) return;
    box.innerHTML = missed.map((m) => `<figure><img src="/api/challenge/${m.i}/image" alt="Face ${m.i + 1}"><figcaption><b>Label: ${cap(m.actual)}</b><br>You: ${cap(m.you)}<br>Model: ${cap(m.model)}</figcaption></figure>`).join("");
  });
}

addEventListener("keydown", (e) => {
  if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key.toLowerCase() === "s") answer("sad");
  if (e.key.toLowerCase() === "n") answer("neutral");
});
call("").then((s) => {
  state = s;
  if (s.ready) at = Math.max(0, s.answers.findIndex((a) => !a));
  draw();
}).catch(() => { main.innerHTML = `<div class="review"><h1>The test could not load</h1><p>Open the dashboard again with the launcher.</p></div>`; });
