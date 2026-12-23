"use strict";
// Draws what the server computed. No statistics happen here.

const $ = (id) => document.getElementById(id);
const REPLAY = document.querySelector('meta[name="lab-mode"]').content === "replay";
const NAMES = { DR: "DR-learner", R: "R-learner", X: "X-learner", T: "T-learner", S: "S-learner", response: "Response model" };
const HILLSTROM = "hillstrom";
const VERDICTS = {
  better: "▲ Better than random",
  worse: "▼ Worse than random",
  "cannot tell": "● Cannot tell from random",
  "not reliable": "✕ Not reliable: poor overlap",
};
const state = { scenario: "clear", size: 8000, seed: 1, model: "DR", budget: 15 };
let options, benchmark, recording, result, latestRequest = 0;

// ---------- data ----------
async function get(path) {
  if (REPLAY && path !== "replay.json") {
    if (!(path in recording.responses)) throw new Error("This recording does not include that experiment.");
    return recording.responses[path];
  }
  const response = await fetch(path);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || `The server answered ${response.status}.`);
  return body;
}

async function load() {
  const request = ++latestRequest;
  document.body.dataset.state = "loading";
  $("problem").hidden = true;
  $("guide-next").disabled = true;
  try {
    const next = state.scenario === HILLSTROM ? hillstromResult(await get("api/hillstrom"))
      : await get(`api/run?scenario=${state.scenario}&n=${state.size}&seed=${state.seed}`);
    if (request !== latestRequest) return; // a newer choice replaced this one
    result = next;
    render();
    document.body.dataset.state = "ready";
  } catch (problem) {
    if (request !== latestRequest) return;
    document.body.dataset.state = "error";
    $("problem").textContent = `${problem.message} Choose the data again, or restart with "make demo" if this continues.`;
    $("problem").hidden = false;
  }
  $("guide-next").disabled = false;
}

function hillstromResult(saved) {
  return { ...saved.main_curves, synthetic: false, unit: "visits",
    lesson: `A real randomised test from 2008: a women's e-mail against no e-mail. Saved result, the middle of ${saved.settings.splits} random splits.` };
}

// ---------- text ----------
const per1000 = (value) => (value * 1000).toFixed(0).replace(/^-0$/, "0").replace("-", "−");
const signed = (value) => (Math.round(value * 1000) > 0 ? "+" : "") + per1000(value);
const percent = (value) => `${Math.round(value * 100)}%`;
const unit = () => result.unit || "orders";
const between = (middle, half) => `${signed(middle - half)} to ${signed(middle + half)}`;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

// ---------- page ----------
function render() {
  $("lesson").textContent = result.lesson;
  $("value-title").textContent = `Policy value: ${unit()} per 1,000 customers`;
  $("footer").textContent = (result.synthetic
    ? "The customers are synthetic, so the true effect is known. Nothing here is real revenue. "
    : "Hillstrom e-mail test, MineThatData, 2008. Only aggregates computed for this project are stored. ")
    + `Trained on ${result.n_train.toLocaleString("en-US")} customers, evaluated on ${result.n_test.toLocaleString("en-US")} others.`;
  renderLegend();
  renderBudget();
}

function renderBudget() {
  if (!result) return;
  $("results").dataset.model = state.model;
  const i = state.budget, budget = result.budgets[i], model = result.models[state.model];
  $("budget").value = i;
  $("budget-text").textContent = percent(budget);
  $("budget").setAttribute("aria-valuetext", `${percent(budget)} of customers`);
  const word = model.verdict[i];
  $("verdict").textContent = VERDICTS[word];
  $("verdict").dataset.word = word;
  $("gain").textContent = `${signed(model.gain[i])} ${unit()} per 1,000 customers, compared with treating a random ${percent(budget)}`;
  $("range").textContent = `95% band ${between(model.gain[i], model.band[i])}.`
    + (model.true_gain ? ` The truth is ${signed(model.true_gain[i])}.` : "")
    + (word === "not reliable" ? ` ${percent(result.without_overlap)} of customers were almost always or almost never treated, so there is almost nobody to compare them with.` : "")
    + (model.enough[i] || i === 0 || i === result.budgets.length - 1 ? "" : " Too few people responded at this budget for the band to be trusted.");
  drawValue();
  drawGain();
  $("who-note").textContent = `Share of each group treated at this budget. The line marks what random picking would give every group. Effect: extra ${unit()} if 1,000 people in the group are treated, with its 95% interval.`;
  renderSegments();
  renderModels();
}

function renderLegend() {
  const items = [["model", NAMES[state.model]], ["random", "Random"]];
  if (state.model !== "response") items.splice(1, 0, ["response", NAMES.response]);
  if (result.synthetic) items.push(["truth", "True gain (lower chart)"]);
  $("legend").replaceChildren(...items.map(([kind, label]) => {
    const item = element("span"), key = svg("svg", { width: 22, height: 8, "aria-hidden": true });
    key.append(svg("line", { x1: 0, x2: 22, y1: 4, y2: 4, class: `line ${kind}` }));
    item.append(key, label);
    return item;
  }));
}

function renderSegments() {
  const i = state.budget, shares = result.models[state.model].segment_share, groups = new Map();
  result.segments.forEach((segment, k) => {
    if (!groups.has(segment.group)) {
      const box = element("div", undefined, "group");
      box.append(element("h3", segment.group));
      groups.set(segment.group, box);
    }
    const row = element("div", undefined, "segment"), track = element("div", undefined, "track");
    const bar = element("i"), random = element("u");
    bar.style.width = percent(shares[k][i]);
    random.style.left = `calc(${percent(result.budgets[i])} - 1px)`;
    track.append(bar, random);
    const truth = "true_effect" in segment ? `, truth ${signed(segment.true_effect)}` : "";
    row.append(element("span", segment.label), track, element("b", percent(shares[k][i])),
      element("small", `Effect ${signed(segment.effect)} (${between(segment.effect, segment.half)})${truth}`));
    groups.get(segment.group).append(row);
  });
  $("segments").replaceChildren(...groups.values());
}

function renderModels() {
  const i = state.budget, budget = percent(result.budgets[i]);
  const runs = result.synthetic && benchmark.scenarios[result.id].models, last = result.budgets.length - 1;
  const heads = ["Ranking", `Policy value (${unit()} per 1,000)`, "Gain over random", "95% band", "Verdict", "Gain over response model (95% interval)"];
  if (result.synthetic) heads.push("True gain", "Called better in 100 runs");
  const row = (cells, current) => {
    const line = element("tr");
    if (current) line.setAttribute("aria-current", "true");
    line.append(...cells.map((cell) => element("td", cell)));
    return line;
  };
  const head = element("tr"), any = result.models.DR, none = result.synthetic ? ["", ""] : [];
  head.append(...heads.map((text) => element("th", text)));
  const rows = [
    row(["Treat nobody", per1000(any.value[0]), "", "", "", "", ...none]),
    row(["Treat everyone", per1000(any.value[last]), "", "", "", "", ...none]),
    row([`Random ${budget}`, per1000(any.value[i] - any.gain[i]), "0", "", "", "", ...none]),
  ];
  for (const name of Object.keys(NAMES)) {
    const model = result.models[name], [difference, half] = [model.versus_response[0][i], model.versus_response[1][i]];
    const cells = [NAMES[name], per1000(model.value[i]), signed(model.gain[i]), between(model.gain[i], model.band[i]),
      VERDICTS[model.verdict[i]], name === "response" ? "" : `${signed(difference)} (${between(difference, half)})`];
    if (runs) cells.push(signed(model.true_gain[i]), percent(runs[name].verdicts.better));
    rows.push(row(cells, name === state.model));
  }
  const body = element("tbody"), top = element("thead");
  top.append(head);
  body.append(...rows);
  $("models").replaceChildren(top, body);
  $("repeat-note").textContent = result.synthetic
    ? "The last column comes from the saved benchmark: 100 fresh samples of 8,000 customers at a 30% budget fixed in advance. One sample can be lucky, so trust it over this one."
    : "The same split is used for every ranking. Medians over 30 splits, so rows need not add up exactly.";
}

// ---------- charts ----------
function svg(tag, attributes) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  return node;
}

const LEFT = 44, RIGHT = 12, TOP = 10, BOTTOM = 26;

function niceStep(span) {
  const rough = span / 4, power = 10 ** Math.floor(Math.log10(rough));
  return [1, 2, 5, 10].map((m) => m * power).find((step) => step >= rough);
}

function frame(holder, height, low, high, name) {
  const width = Math.max(260, holder.clientWidth), step = niceStep(high - low);
  low = Math.floor(low / step) * step;
  high = Math.ceil(high / step) * step;
  const x = (k) => LEFT + (width - LEFT - RIGHT) * result.budgets[k];
  const y = (value) => TOP + (height - TOP - BOTTOM) * (high - value) / (high - low);
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "img", "aria-label": name });
  for (let value = low; value <= high + step / 2; value += step) {
    root.append(svg("line", { x1: LEFT, x2: width - RIGHT, y1: y(value), y2: y(value), class: "grid" }));
    const label = svg("text", { x: LEFT - 6, y: y(value) + 4, "text-anchor": "end" });
    label.textContent = per1000(value);
    root.append(label);
  }
  for (const k of [0, 10, 20, 30, 40, 50]) {
    const label = svg("text", { x: x(k), y: height - 6, "text-anchor": k === 50 ? "end" : "middle" });
    label.textContent = percent(result.budgets[k]);
    root.append(label);
  }
  holder.replaceChildren(root);
  const line = (values, kind) => root.append(svg("path", { d: "M" + values.map((v, k) => `${x(k)},${y(v)}`).join("L"), class: `line ${kind}` }));
  const area = (middle, half, kind, shown) => {
    const points = [...middle.keys()].filter((k) => !shown || shown[k]);
    if (points.length < 2) return;
    root.append(svg("path", { class: kind, d: "M" + [...points.map((k) => `${x(k)},${y(middle[k] + half[k])}`),
      ...points.reverse().map((k) => `${x(k)},${y(middle[k] - half[k])}`)].join("L") + "Z" }));
  };
  const mark = (value) => {
    const k = state.budget;
    root.append(svg("line", { x1: x(k), x2: x(k), y1: TOP, y2: height - BOTTOM, class: "marker" }),
      svg("circle", { cx: x(k), cy: y(value), r: 6, class: "dot" }));
  };
  return { line, area, mark };
}

function drawValue() {
  const model = result.models[state.model], other = result.models.response, i = state.budget;
  const random = model.value.map((value, k) => value - model.gain[k]);
  const all = Object.values(result.models).flatMap((m) => m.value.flatMap((v, k) => [v - m.value_half[k], v + m.value_half[k]]));
  const plot = frame($("value-plot"), 250, Math.min(...all), Math.max(...all),
    `Policy value by budget. At ${percent(result.budgets[i])}: ${NAMES[state.model]} ${per1000(model.value[i])}, random ${per1000(random[i])} ${unit()} per 1,000.`);
  plot.area(model.value, model.value_half, "outer");
  plot.line(random, "random");
  if (state.model !== "response") plot.line(other.value, "response");
  plot.line(model.value, "model");
  plot.mark(model.value[i]);
}

function drawGain() {
  const model = result.models[state.model], i = state.budget;
  const all = [0, ...Object.values(result.models).flatMap((m) => m.gain.flatMap((v, k) => [v - m.band[k], v + m.band[k]]))];
  const plot = frame($("gain-plot"), 210, Math.min(...all), Math.max(...all),
    `Gain over random by budget. At ${percent(result.budgets[i])}: ${signed(model.gain[i])}, band ${between(model.gain[i], model.band[i])}.`);
  plot.area(model.gain, model.band, "outer", model.enough);
  plot.area(model.gain, model.half, "inner", model.enough);
  plot.line(model.gain.map(() => 0), "random");
  if (model.true_gain) plot.line(model.true_gain, "truth");
  plot.line(model.gain, "model");
  plot.mark(model.gain[i]);
}

// ---------- guided demo ----------
const STEPS = [
  { set: { scenario: "clear", model: "DR", budget: 15 }, look: "answer", title: "You can only treat 30% of customers",
    text: "These customers are synthetic. Half were treated at random. The DR-learner studied one half and picks who to treat in the other. The verdict asks: is that better than picking 30% at random?" },
  { set: { scenario: "clear", model: "DR", budget: 35 }, look: "answer", title: "A bigger budget is not a bigger win",
    text: "At 70% the ranking has run out of people who gain much, so its edge over random shrinks until this much data cannot show it. At 0% and 100% there is no edge at all: everyone gets the same." },
  { set: { scenario: "trap", model: "response", budget: 15, size: 32000 }, look: "answer", title: "The popular shortcut can backfire",
    text: "The response model picks people likely to order. Here they would order anyway, so it does worse than random. It took 32,000 customers to see this: with 8,000 the lab could not tell." },
  { set: { scenario: "flat", model: "DR", budget: 15 }, look: "answer", title: "Sometimes there is nobody better to pick",
    text: "Treatment works, but equally for everyone. The true gain is zero at every budget. The right answer is \"cannot tell\", not a story about a winning segment." },
  { set: { scenario: "poor_overlap", model: "DR", budget: 15 }, look: "answer", title: "The lab refuses to answer",
    text: "Nobody randomised this data. Some customers were almost always treated and others almost never, so there is no fair comparison for them. The lab gives no verdict, whatever the interval says." },
  { set: { scenario: "hidden", model: "DR", budget: 25 }, look: "answer", title: "A failure it cannot catch",
    text: "An unrecorded trait drove both treatment and orders on mobile. The lab says better than random. The truth is zero. No check on this data can reveal that; only randomising can." },
  { set: { scenario: HILLSTROM, model: "DR", budget: 15 }, look: "compare", title: "A real randomised test",
    text: "In this 2008 e-mail test the DR-learner beats random picking. But look at its row against the response model: that interval includes zero. This data cannot say that uplift modelling was worth the extra work." },
];
let step = 0;

function showStep(index) {
  step = index;
  const { set, look, title, text } = STEPS[index];
  Object.assign(state, { size: 8000, seed: 1 }, set);
  $("guide").hidden = false;
  $("guide-count").textContent = `${REPLAY ? "Recorded replay. " : ""}Step ${index + 1} of ${STEPS.length}`;
  $("guide-title").textContent = title;
  $("guide-text").textContent = text;
  $("guide-next").textContent = index + 1 < STEPS.length ? "Next" : "Finish";
  syncControls();
  load().then(() => {
    const smooth = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    const top = $(look).getBoundingClientRect().top + scrollY - (REPLAY ? $("replay-notice").offsetHeight : 0) - 8;
    scrollTo({ top, behavior: smooth ? "smooth" : "auto" });
  });
  $("guide-title").focus({ preventScroll: true });
}

function closeGuide() {
  $("guide").hidden = true;
  $("guide-start").focus();
}

// ---------- controls ----------
function syncControls() {
  $("scenario").value = state.scenario;
  $("size").value = state.size;
  $("model").value = state.model;
  $("size").disabled = $("redraw").disabled = REPLAY || state.scenario === HILLSTROM;
}

function option(value, text) {
  const node = element("option", text);
  node.value = value;
  return node;
}

function fillControls() {
  const groups = [
    ["Synthetic, treated at random", options.scenarios.filter((s) => s.randomised)],
    ["Synthetic, not randomised", options.scenarios.filter((s) => !s.randomised)],
    ["Public data", [{ id: HILLSTROM, title: "Hillstrom e-mail test" }]],
  ];
  $("scenario").replaceChildren(...groups.map(([label, items]) => {
    const group = element("optgroup");
    group.label = label;
    group.append(...items.map((item) => option(item.id, item.title)));
    return group;
  }));
  $("size").replaceChildren(...options.sizes.map((n) => option(n, n.toLocaleString("en-US"))));
  $("model").replaceChildren(...Object.entries(NAMES).map(([key, name]) => option(key, name)));
  if (REPLAY) $("redraw").title = $("size").title = "Not available in the recording. Run the app to draw new customers.";
}

function listen() {
  $("controls").addEventListener("submit", (event) => event.preventDefault());
  $("scenario").addEventListener("change", (event) => { state.scenario = event.target.value; if (REPLAY) state.size = 8000; syncControls(); load(); });
  $("size").addEventListener("change", (event) => { state.size = Number(event.target.value); load(); });
  $("model").addEventListener("change", (event) => { state.model = event.target.value; if (result) { renderLegend(); renderBudget(); } });
  $("redraw").addEventListener("click", () => { state.seed = (state.seed + 1) % (options.max_seed + 1); load(); });
  $("budget").addEventListener("input", (event) => { state.budget = Number(event.target.value); renderBudget(); });
  $("guide-start").addEventListener("click", () => showStep(0));
  $("guide-next").addEventListener("click", () => (step + 1 < STEPS.length ? showStep(step + 1) : closeGuide()));
  $("guide-close").addEventListener("click", closeGuide);
  for (const plot of document.querySelectorAll(".plot")) {
    const move = (event) => {
      if (!result) return;
      const box = plot.getBoundingClientRect(), share = (event.clientX - box.left - LEFT) / (box.width - LEFT - RIGHT);
      state.budget = Math.round(Math.min(1, Math.max(0, share)) * 50);
      renderBudget();
    };
    plot.addEventListener("pointerdown", move);
    plot.addEventListener("pointermove", (event) => { if (event.buttons) move(event); });
  }
  let width = innerWidth;
  addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; renderBudget(); } });
}

async function main() {
  if (REPLAY) {
    recording = await (await fetch("replay.json")).json();
    $("replay-notice").textContent = `Recorded replay: saved results from ${recording.recorded_at.slice(0, 10)}, nothing is computed here. The slider works.`;
    $("replay-notice").hidden = false;
  }
  [options, benchmark] = await Promise.all([get("api/options"), get("api/benchmark")]);
  fillControls();
  syncControls();
  listen();
  await load();
}

main().catch((problem) => {
  document.body.dataset.state = "error";
  $("problem").textContent = `The lab could not start: ${problem.message} Reload the page, or run "make demo" again.`;
  $("problem").hidden = false;
});
