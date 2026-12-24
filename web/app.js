"use strict";
const $ = (sel, root = document) => root.querySelector(sel);
const esc = (v) => String(v).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const cap = (s) => s[0].toUpperCase() + s.slice(1);
const pct = (v) => (100 * v).toFixed(1) + "%";
const count = (n) => n.toLocaleString("en-US");
const who = (e) => `<span class="who">${drawn(e, { size: 32, fill: "#ffc21f", brows: false, width: 6 })}${cap(e)}</span>`;
const EMOTIONS = ["happy", "sad", "surprise", "neutral"];

/* The shared copy (emotion/public.py) carries its figures in the page and has no server. */
const SHARED = typeof SNAPSHOT !== "undefined";

async function api(path, options) {
  if (SHARED) return SNAPSHOT[path];
  let response;
  try {
    response = await fetch("/api/" + path, options);
  } catch {
    throw new Error("The dashboard's server has stopped. Open it again with the launcher.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.message || "Something went wrong. Reload the page and try again.");
  return body;
}
const empty = (text) => `<section class="empty"><h1>No results yet</h1><p>${text}</p></section>`;

/* ---------- Results ---------- */

const HEAT = [[0, "f8f3fa"], [.03, "f3eaf6"], [.0625, "ecdff1"], [.156, "dfc8e7"], [.28, "cdabd9"], [.6875, "6d3a80"], [.78, "5d2d70"], [.906, "4a1f5a"], [1, "40184f"]];
function heat(share) {
  const i = Math.max(1, HEAT.findIndex(([at]) => share <= at));
  const [[a, from], [b, to]] = [HEAT[i - 1], HEAT[i]];
  const mix = [0, 2, 4].map((k) => {
    const [x, y] = [from, to].map((h) => parseInt(h.slice(k, k + 2), 16));
    return Math.round(x + (y - x) * (share - a) / (b - a));
  });
  return `background:rgb(${mix});color:${share > .45 ? "#fff" : "#2e1437"}`;
}

async function results(main) {
  const [r, duel] = await Promise.all([api("results"), api("challenge")]);
  if (!r.ready) {
    main.innerHTML = empty("Results appear here once the models have been trained on your dataset.");
    return;
  }
  const t = r.test, totals = t.matrix.map((row) => row.reduce((a, b) => a + b));
  const same = totals.every((n) => n === totals[0]);
  const ranked = [...r.classes].sort((a, b) => t.per_class[b].f1 - t.per_class[a].f1);
  main.innerHTML = `
  <section class="split">
    <div class="yellow">
      <div><h1>${esc(r.headline.title)}</h1><p class="lead">${esc(r.headline.text)}</p></div>
      <div class="faces">${r.headline.faces.map((f) => drawn(f, { size: 120 })).join("")}</div>
      <div class="scores">
        <div><div class="big">${pct(t.accuracy)}</div>Test accuracy, ${count(t.correct)} of ${count(t.total)} correct</div>
        <div><div class="mid">${t.macro_f1.toFixed(2)}</div>Macro F1</div>
      </div>
    </div>
    <div class="white">
      <h2>What the model said for each real emotion</h2>
      <p class="muted">Rows are the true label, columns the prediction. ${same ? `Each row adds up to ${count(totals[0])} test images.` : "Each row adds up to that emotion's test images."}</p>
      <div class="scroll"><table class="matrix">
        <thead><tr><th scope="col">True label</th>${r.classes.map((c) => `<th scope="col">${cap(c)}</th>`).join("")}</tr></thead>
        <tbody>${t.matrix.map((row, i) => `<tr><th scope="row">${who(r.classes[i])}</th>${row.map((n) => `<td style="${heat(totals[i] ? n / totals[i] : 0)}">${count(n)}</td>`).join("")}</tr>`).join("")}</tbody>
      </table></div>
    </div>
  </section>
  <section class="band pale">
    <h2>Scores by emotion</h2>
    <div class="scroll"><table class="list emotion-scores num">
      <thead><tr><th scope="col">Emotion</th><th scope="col">Recall: real ones it caught</th><th scope="col">Precision: how often it was right</th><th scope="col">F1</th></tr></thead>
      <tbody>${ranked.map((c) => { const s = t.per_class[c]; return `<tr><th scope="row">${who(c)}</th><td>${pct(s.recall)}</td><td>${pct(s.precision)}</td><td>${s.f1.toFixed(2)}</td></tr>`; }).join("")}</tbody>
    </table></div>
  </section>
  ${duel.ready ? `<section class="band closing"><h2>${icon("you", 32)} ${duel.result ? esc(duel.result.title) : "Can you read a face better than the model?"}</h2>
    <div><p>${duel.result ? `On the same ${duel.result.total} sad and neutral faces. ${esc(duel.result.text)}` : `Sort ${duel.total} sad and neutral faces yourself, then see how the model did on the same ones.`}</p>
    ${SHARED ? "" : `<p class="reason"><a href="/challenge">${duel.result ? "See where you differed" : duel.answers.some(Boolean) ? "Carry on with the test" : "Take the test"}</a></p>`}</div></section>` : ""}`;
}

/* ---------- Model choice ---------- */

async function models(main) {
  const r = await api("results");
  if (!r.ready) {
    main.innerHTML = empty("The model comparison appears here once the models have been trained on your dataset.");
    return;
  }
  const names = Object.keys(r.models).sort((a, b) => r.models[b].val_f1 - r.models[a].val_f1);
  const best = r.models[r.winner], c = r.confidence, notes = r.confidence_notes;
  main.innerHTML = `
  <section class="yellow hero"><h1>${esc(best.label)} scored best on the validation images</h1>
    <div class="totals num"><div><div class="mid">${pct(best.val_acc)}</div>Validation accuracy</div><div><div class="mid">${best.val_f1.toFixed(2)}</div>Macro F1</div></div></section>
  <section class="columns">
    <div>
      <h2>Models compared</h2>
      <p class="muted">Accuracy on the validation images. Pick a model for details.</p>
      <div class="models">${names.map((n) => { const m = r.models[n]; return `<button type="button" data-model="${esc(n)}">
        <span class="row"><span>${esc(m.label)}</span><b class="num">${pct(m.val_acc)}</b></span>
        <span class="track"><span class="fill ${n === r.winner ? "top" : ""}" style="width:${100 * m.val_acc}%"></span></span></button>`; }).join("")}</div>
      <p class="note" aria-live="polite"></p>
    </div>
    <div class="curve"></div>
  </section>
  ${c ? `<section class="band pale">
    <div class="cut-head">
      <div><h2>How often it answers, and how often it is right</h2>
        <p class="muted">Below the cut-off, the model says “Not sure”. Move the slider to see what changes.</p></div>
      <div class="cut"><label for="cut">Cut-off <output class="num" id="cut-value"></output></label>
        <input type="range" id="cut" min="40" max="95" step="5" value="${r.cutoff}">
        <p class="muted">Only for exploring. ${SHARED ? "The project itself" : "Try a photo"} always uses ${r.cutoff}%.</p></div>
    </div>
    <div class="scroll"><table class="list cutoffs num">
      <thead><tr><th scope="col">When the model leans to</th><th scope="col">It gives an answer</th><th scope="col">Right when it answers</th><th scope="col">Cut-off to be right 85% of the time</th></tr></thead>
      <tbody id="cut-rows"></tbody>
    </table></div>
    <p class="muted" id="cut-note">From ${count(c.images)} validation images. They also helped pick the model, so expect slightly lower figures on new photos.</p>
  </section>
  <section class="columns">
    <div><h2>${esc(notes.title)}</h2><p class="muted">${esc(notes.text)}</p>
      <div class="scroll"><table class="list num bands"><thead><tr><th scope="col">How sure it was</th><th scope="col">Images</th><th scope="col">Average score</th><th scope="col">Actually right</th></tr></thead>
        <tbody>${c.bands.map((b) => `<tr><th scope="row">${b.from ? `${b.from}% to ${b.to}%` : `Under ${b.to}%`}</th><td>${count(b.images)}</td><td>${pct(b.confidence)}</td><td>${pct(b.right / b.images)}</td></tr>`).join("")}</tbody></table></div></div>
    <div><h2>One cut-off or four?</h2><p class="reason">${esc(notes.cutoff_text)}</p></div>
  </section>` : `<section class="band pale"><h2>No confidence figures yet</h2><p>Run the scoring step in the README again to add them. It will not score the test images a second time.</p></section>`}`;
  const pick = (name) => {
    const m = r.models[name];
    main.querySelectorAll("[data-model]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.model === name));
    $(".note", main).textContent = `${name === r.winner ? "Highest validation macro F1, so it is the model used across this dashboard. " : ""}Validation macro F1: ${m.val_f1.toFixed(2)}. ${m.note}`;
    $(".curve", main).innerHTML = `<h2>${esc(m.curve_headline)}</h2><p class="muted">${esc(m.label)}: accuracy by epoch. The epoch ${m.best_epoch} weights are kept.</p>${chart(m)}`;
  };
  main.querySelectorAll("[data-model]").forEach((b) => b.addEventListener("click", () => pick(b.dataset.model)));
  pick(r.winner);
  if (!c) return;
  const slider = $("#cut", main);
  const row = (name, leaned, answered, right, need) => {
    const share = leaned ? answered / leaned : 0;
    return `<tr><th scope="row">${name}</th><td><div class="meter"><span class="track"><span class="fill top" style="width:${100 * share}%"></span></span><b>${Math.round(100 * share)}%</b></div></td>
      <td><b>${answered ? Math.round(100 * right / answered) + "%" : "No answers"}</b></td><td>${need}</td></tr>`;
  };
  const move = () => {
    const at = c.cutoffs.indexOf(Number(slider.value)), sum = [0, 0, 0];
    const rows = r.classes.map((e) => {
      const v = c.by_emotion[e], n = [v.leaned, v.answered[at], v.right[at]], need = notes.needed[e];
      n.forEach((x, i) => { sum[i] += x; });
      return row(who(e), ...n, need === null ? "Never reaches it" : need === c.cutoffs[0] ? "None needed" : need + "%");
    });
    $("#cut-value", main).textContent = slider.value + "%";
    slider.setAttribute("aria-valuetext", slider.value + "%");
    $("#cut-rows", main).innerHTML = rows.join("") + row("All four", ...sum, "");
  };
  slider.addEventListener("input", move);
  move();
}

function chart({ history, best_epoch: best }) {
  const last = history.length, lowest = Math.min(...history.flatMap((h) => [h.train_acc, h.val_acc]));
  const floor = Math.min(.8, Math.floor(lowest * 5) / 5);
  const x = (e) => 40 + (last > 1 ? (e - 1) / (last - 1) : .5) * 486;
  const y = (v) => 10 + (1 - v) / (1 - floor) * 180;
  const line = (key, colour) => `<polyline points="${history.map((h) => `${x(h.epoch).toFixed(1)},${y(h[key]).toFixed(1)}`).join(" ")}" fill="none" stroke="${colour}" stroke-width="3"/>`;
  let grid = "", labels = "";
  for (let v = floor; v < 1.001; v += .2) {
    grid += `<path d="M40 ${y(v)}H526"/>`;
    labels += `<text x="0" y="${y(v) + 5}">${Math.round(v * 100)}%</text>`;
  }
  const ticks = [best];
  for (const e of [1, last, Math.round((1 + last) / 2)]) if (ticks.every((t) => Math.abs(x(t) - x(e)) > 28)) ticks.push(e);
  labels += ticks.map((e) => `<text x="${x(e)}" y="216" text-anchor="middle">${e}</text>`).join("");
  const end = history[last - 1], kept = history[best - 1];
  let a = y(end.train_acc) + 4, b = y(end.val_acc) + 4;
  if (Math.abs(a - b) < 18) { const mid = (a + b) / 2, up = a <= b ? -9 : 9; a = mid + up; b = mid - up; }
  const about = `Training accuracy goes from ${pct(history[0].train_acc)} to ${pct(end.train_acc)}. Validation accuracy goes from ${pct(history[0].val_acc)} to ${pct(end.val_acc)}, and is ${pct(kept.val_acc)} at epoch ${best}.`;
  return `<svg class="chart" viewBox="0 0 606 236" role="img" aria-label="${about}"><g stroke="#e6d9ea">${grid}</g><g fill="#6a5670">${labels}</g>
    <path d="M${x(best)} 10V190" stroke="#2e1437" stroke-dasharray="4 4"/>${line("train_acc", "#b98bc9")}${line("val_acc", "#2e1437")}
    <circle cx="${x(best)}" cy="${y(kept.val_acc)}" r="6" fill="#ffc21f" stroke="#2e1437" stroke-width="3"/>
    <g font-weight="600" fill="#2e1437"><text x="534" y="${a}">Training</text><text x="534" y="${b}">Validation</text></g></svg>`;
}

/* ---------- What it means ---------- */

async function meaning(main) {
  const m = await api("meaning");
  if (!m.ready) {
    main.innerHTML = empty("This page is written from the results, so it appears once the models have been trained and scored.");
    return;
  }
  const part = (title, items, cls) => `<section class="band points ${cls}"><h2>${title}</h2><dl>${items.map((i) => `<div class="point"><span class="badge">${icon(i.icon, 24)}</span><dt>${esc(i.title)}</dt><dd>${esc(i.text)}</dd></div>`).join("")}</dl></section>`;
  main.innerHTML = `<section class="yellow hero"><div><h1>${esc(m.title)}</h1><p class="lead">${esc(m.source)}</p></div></section>
    ${part("Implications", m.implications, "")}${part("Recommendations", m.recommendations, "pale")}${part("Improvements", m.improvements, "")}`;
}

/* ---------- Try a photo ---------- */

async function photo(main) {
  const [state, r] = await Promise.all([api("faces"), api("results")]);
  if (!state.ready) {
    main.innerHTML = empty("You can try a photo here once the models have been trained.");
    return;
  }
  const rate = r.val_not_sure_rate;
  main.innerHTML = `
  <section class="split">
    <div class="yellow stage">
      <div class="portrait" id="stage"></div>
      <div class="picker">
        <div class="row"><span>Test faces to try</span><label><input type="checkbox" id="hide"> Hide dataset faces</label></div>
        <div class="thumbs"></div>
      </div>
    </div>
    <div class="white answer">
      <div aria-live="polite"><h1 id="verdict"></h1><p class="why" id="why"></p></div>
      <div class="sure"><h2>How sure the model is</h2>${EMOTIONS.map((e) => `<div data-bar="${e}">${who(e)}<span class="track"><span class="fill"></span></span><b class="num"></b></div>`).join("")}</div>
      <div class="upload"><label for="file">${icon("photo", 24)} Use your own photo</label>
        <input id="file" type="file" accept="image/png,image/jpeg">
        <p class="muted">One face, looking at the camera, as a JPG or PNG. The photo is checked in memory and never saved.</p></div>
      <p class="muted">The model reads an expression, not what someone feels. Do not use it to judge mental health, honesty or mood.
        It answered “Not sure” for ${pct(rate)} of the validation images.</p>
    </div>
  </section>`;
  const thumbs = $(".thumbs", main), hide = $("#hide", main), file = $("#file", main);
  let turn = 0, showing = null; // showing: null, "own", or a dataset face's number

  function show(verdict, why, scores, picture) {
    $("#verdict", main).textContent = verdict;
    $("#why", main).textContent = why;
    const top = scores && Math.max(...Object.values(scores));
    for (const e of EMOTIONS) {
      const bar = $(`[data-bar=${e}]`, main), v = scores ? scores[e] : 0;
      $(".fill", bar).style.width = 100 * v + "%";
      $(".fill", bar).classList.toggle("top", Boolean(scores) && v === top);
      // 59.7% must not read as 60% next to "Not sure".
      $("b", bar).textContent = !scores ? "–" : v < .6 && Math.round(100 * v) === 60 ? Math.floor(1000 * v) / 10 + "%" : Math.round(100 * v) + "%";
    }
    $("#stage", main).innerHTML = picture
      ? `<img class="portrait" src="data:image/png;base64,${picture}" alt="The face crop the model saw">` : drawn("happy", { cls: "portrait", width: 4 });
    thumbs.querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", i === showing));
  }
  function reset() {
    turn++;
    showing = null;
    show("Pick a face", hide.checked ? "Choose your own photo to see what the model says." : "Choose a test face or your own photo to see what the model says.");
  }
  async function classify(source, path, body) {
    const mine = ++turn;
    showing = source;
    show("Looking…", "");
    try {
      const a = await api(path, { method: "POST", body });
      if (mine === turn) show(a.verdict, a.why, a.scores, a.crop_png);
    } catch (e) {
      if (mine === turn) show("No answer", e.message);
    }
  }
  function drawThumbs() {
    const real = !hide.checked && state.faces.length;
    thumbs.innerHTML = real
      ? state.faces.map((f, i) => `<button type="button" data-face="${i}" aria-label="Test face ${i + 1}, labelled ${esc(f.emotion)}"><img src="/api/faces/${i}" alt=""></button>`).join("")
      : Object.keys(FACES).map((f) => `<div>${drawn(f)}</div>`).join("");
    thumbs.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      file.value = "";
      classify(Number(b.dataset.face), `faces/${b.dataset.face}/predict`);
    }));
  }
  hide.checked = localStorage.getItem("hideFaces") === "yes";
  hide.addEventListener("change", () => {
    localStorage.setItem("hideFaces", hide.checked ? "yes" : "no");
    drawThumbs();
    if (showing !== "own") reset();
  });
  file.addEventListener("change", () => {
    if (!file.files.length) return;
    if (file.files[0].size > 10 * 1024 * 1024) {
      turn++;
      showing = "own";
      show("No answer", "That photo is too big. Choose one under 10 MB and 60 megapixels.");
    } else classify("own", "predict", file.files[0]);
  });
  drawThumbs();
  reset();
}

/* ---------- Dataset ---------- */

async function dataset(main) {
  const d = await api("dataset");
  if (!d.ready) {
    main.innerHTML = empty("Counts and checks appear here once your dataset has been loaded.");
    return;
  }
  const splits = ["train", "validation", "test"], order = ["happy", "sad", "neutral", "surprise"];
  const total = Object.fromEntries(splits.map((s) => [s, Object.values(d.counts[s]).reduce((a, b) => a + b)]));
  const step = 100 / total.test;
  main.innerHTML = `
  <section class="yellow hero"><h1>${esc(d.headline)}</h1>
    <div class="totals num">${splits.map((s) => `<div><div class="mid">${count(total[s])}</div>${cap(s)}</div>`).join("")}</div></section>
  <section class="columns">
    <div class="folders">
      <div class="head"><h2>Images per emotion</h2><div class="tabs" role="group" aria-label="Folder">${splits.map((s) => `<button type="button" data-split="${s}">${cap(s)}</button>`).join("")}</div></div>
      <div class="folders" id="counts"></div>
      <p class="muted" id="split-note"></p>
    </div>
    <div class="checks">
      <h2>Checks before training</h2>
      <table class="list"><thead><tr><th scope="col" style="width:66%">Check</th><th scope="col">Result</th></tr></thead>
        <tbody>${d.checks.map((c) => `<tr><th scope="row">${esc(c.check)}</th><td>${c.ok ? esc(c.result) : `<span class="flag">${esc(c.result)}</span>`}</td></tr>`).join("")}</tbody></table>
      ${d.left_out ? `<p class="muted">${count(d.left_out)} training ${d.left_out === 1 ? "file was" : "files were"} left out: unreadable, or the same photo as a validation or test picture.</p>` : ""}
      ${d.shared.length ? `<details><summary>See the matches</summary><ul>${d.shared.map((g) => `<li>${g.map(esc).join(" and ")}</li>`).join("")}</ul></details>` : ""}
      <p><a href="/review">Check 100 labels yourself</a></p>
    </div>
  </section>
  <section class="band pale closing">
    <h2>${total.test < 1000 ? "A small test folder makes close results hard to call" : "The test folder is used once, at the end"}</h2>
    <p>With ${count(total.test)} test images, one extra mistake moves accuracy by ${step < .1 ? "less than 0.1" : step.toFixed(1)} points. The model is chosen on validation scores, and the test images are used once at the end.</p>
  </section>`;
  const pick = (s) => {
    main.querySelectorAll("[data-split]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.split === s));
    const most = Math.max(...Object.values(d.counts[s]), 1);
    $("#counts", main).innerHTML = order.map((e) => `<div class="count">${drawn(e, { size: 56, fill: "#ffc21f", brows: false })}<span>${cap(e)}</span><span class="fill top" style="width:${100 * d.counts[s][e] / most}%"></span><b class="num">${count(d.counts[s][e])}</b></div>`).join("");
    $("#split-note", main).textContent = d.notes[s];
  };
  main.querySelectorAll("[data-split]").forEach((b) => b.addEventListener("click", () => pick(b.dataset.split)));
  pick("train");
}

/* ---------- Tabs ---------- */

const TABS = { results, models, meaning, photo, dataset };
document.querySelectorAll("nav a").forEach((a) => a.insertAdjacentHTML("afterbegin", icon(a.hash.slice(1))));
async function route() {
  const wanted = location.hash.slice(1), name = wanted in TABS && $("#tab-" + wanted) ? wanted : "results";
  document.querySelectorAll("nav a").forEach((a) => a.hash === "#" + name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  for (const tab in TABS) if ($("#tab-" + tab)) $("#tab-" + tab).hidden = tab !== name;
  const main = $("#tab-" + name);
  document.title = $("nav [aria-current]").textContent + " · Facial emotion recognition";
  if (main.childElementCount) return;
  try {
    await TABS[name](main);
  } catch (e) {
    main.innerHTML = `<section class="empty"><h1>This tab could not load</h1><p>${esc(e.message)}</p></section>`;
  }
}
addEventListener("hashchange", () => { scrollTo(0, 0); route(); });
route();
