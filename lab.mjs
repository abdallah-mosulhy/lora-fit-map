import { readBlob } from "./headers.mjs";
import { inspect, parseConfig, checkShardNames, MAX_CONFIG, MAX_TOTAL } from "./fit.mjs";
import { sample } from "./sample.mjs";

const $ = (id) => document.getElementById(id);
function el(tag, text, cls) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (cls) element.className = cls;
  return element;
}
const title = { fit: "Shape fit", review: "Review", mismatch: "Mismatch" };
const fmt = (t) => (t ? t.shape.join(" × ") : "—");
const sources = {
  adapter: ["LoRA adapter", "One .safetensors file", "M5 5h14v5H5zM5 14h14v5H5z"],
  base: ["Base model", "All .safetensors shards", "M3 7l9-4 9 4-9 4zM3 12l9 4 9-4M3 17l9 4 9-4"],
  config: [
    "Rank config · optional",
    "adapter_config.json",
    "M9 4H6v6l-3 2 3 2v6h3M15 4h3v6l3 2-3 2v6h-3",
  ],
};
let epoch = 0,
  report = null,
  selected = null,
  page = 0;
const chosen = { adapter: [], base: [], config: [] };
const fileLabels = {};
function describeFile(id) {
  const { pick, label, plus } = fileLabels[id],
    files = chosen[id];
  pick.classList.toggle("ready", !!files.length);
  label.textContent =
    files.length > 1 ? files.length + " base files" : (files[0]?.name ?? sources[id][1]);
  plus.textContent = files.length ? "✓" : "+";
}
for (const [id, [label, desc, d]] of Object.entries(sources)) {
  const pick = el("label", null, "pick");
  const icon = el("span", null, "badge");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  const shape = document.createElementNS(svg.namespaceURI, "path");
  shape.setAttribute("d", d);
  svg.append(shape);
  icon.append(svg);
  const name = el("span", null, "name"),
    hint = el("small", desc);
  name.append(el("strong", label), hint);
  const input = el("input"),
    plus = el("span", "+", "plus");
  input.type = "file";
  input.id = id;
  input.multiple = id === "base";
  input.setAttribute("aria-label", label);
  input.accept = id === "config" ? ".json" : ".safetensors";
  pick.append(icon, name, plus, input);
  $("inputs").append(pick);
  fileLabels[id] = { pick, label: hint, plus };
  function choose(files) {
    if (!files.length) return;
    chosen[id] = [...files];
    input.value = "";
    describeFile(id);
    start(false);
  }
  input.onchange = () => choose(input.files);
  pick.ondragover = (e) => {
    e.preventDefault();
    pick.classList.add("over");
  };
  pick.ondragleave = () => pick.classList.remove("over");
  pick.ondrop = (e) => {
    e.preventDefault();
    pick.classList.remove("over");
    choose(e.dataTransfer.files);
  };
}

async function analyzeFiles(files, job) {
  const { adapter, base, config } = files;
  if (adapter.length !== 1 || config.length > 1)
    throw Error("Choose one adapter and at most one config file.");
  if (config[0]?.size > MAX_CONFIG) throw Error("Config exceeds 1 MiB.");
  checkShardNames(base.map((f) => f.name));
  const a = await readBlob(adapter[0]);
  let bytes = a.bytesRead;
  const shards = [];
  for (const [i, file] of base.entries()) {
    if (job !== epoch) return;
    $("source").textContent = "Reading base header " + (i + 1) + " / " + base.length;
    const part = await readBlob(file);
    bytes += part.bytesRead;
    if (bytes > MAX_TOTAL) throw Error("Combined headers exceed 64 MiB");
    shards.push({ name: file.name, ...part });
  }
  const cfg = config[0]
    ? parseConfig(new TextDecoder("utf-8", { fatal: true }).decode(await config[0].arrayBuffer()))
    : null;
  return inspect(a, shards, cfg);
}

async function start(example, fixed = false) {
  const job = ++epoch;
  report = selected = null;
  $("results").hidden = $("error").hidden = $("waiting").hidden = true;
  $("source").textContent = "";
  $("filter").value = "all";
  $("search").value = "";
  $("broken").setAttribute("aria-pressed", String(example && !fixed));
  $("correct").setAttribute("aria-pressed", String(example && fixed));
  $("reset").hidden = example;
  if (example) {
    for (const id of Object.keys(sources)) {
      chosen[id] = [];
      describeFile(id);
    }
  } else if (!chosen.adapter.length || !chosen.base.length) {
    $("waiting").textContent =
      "Select both the adapter and the base files to inspect your model. The config is optional.";
    $("waiting").hidden = false;
    return;
  }
  try {
    let files = { ...chosen };
    if (example) {
      const demo = sample(fixed);
      files = {
        adapter: [new File([demo.adapter], "adapter_model.safetensors")],
        base: [new File([demo.base], "model.safetensors")],
        config: [new File([JSON.stringify(demo.config)], "adapter_config.json")],
      };
    }
    const result = await analyzeFiles(files, job);
    if (job !== epoch) return;
    report = result;
    $("source").textContent =
      (example ? "Synthetic example" : "Local files") +
      " · " +
      report.inputs.bytesRead.toLocaleString("en-US") +
      " header bytes · " +
      report.inputs.files +
      " tensor files";
    $("stats").replaceChildren();
    for (const [key, label] of [
      ["fit", "shape fit"],
      ["mismatch", "mismatch"],
      ["review", "review"],
    ]) {
      const stat = el("span", null, key);
      stat.append(el("b", report.summary[key]), document.createTextNode(label));
      $("stats").append(stat);
    }
    $("results").hidden = false;
    $("evidence").open = false;
    extras();
    refresh();
  } catch (err) {
    if (job !== epoch) return;
    report = null;
    $("results").hidden = true;
    $("source").textContent = "No result";
    $("error").textContent = "Inspection stopped. " + err.message;
    $("error").hidden = false;
  }
}

function locationFor(row) {
  const match = /^(.*?)(?:^|\.)(\d+)\.(.+)$/.exec(row.name);
  const slot = row.slot ? " · " + row.slot : "";
  if (match) return [match[1], match[2], match[3] + slot];
  return [row.name, "", "matrix" + slot];
}
function group(rows) {
  const grouped = new Map(),
    cols = new Set(),
    prefixes = new Set();
  for (const row of rows) {
    const [prefix, idx, col] = locationFor(row);
    const key = JSON.stringify([prefix, idx]);
    if (!grouped.has(key)) grouped.set(key, { prefix, idx, cells: new Map() });
    const unit = grouped.get(key);
    if (unit.cells.has(col)) return flat(rows);
    unit.cells.set(col, row);
    prefixes.add(prefix);
    cols.add(col);
    if (cols.size > 12) return flat(rows);
  }
  const groupedNames = [...cols];
  const common = groupedNames.length > 1 ? groupedNames[0].split(".").slice(0, -1) : [];
  while (common.length && !groupedNames.every((n) => n.startsWith(common.join(".") + ".")))
    common.pop();
  const simplify = (key) => (common.length ? key.slice(common.join(".").length + 1) : key);
  const order = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
  const sortValue = (k) => (order.includes(simplify(k)) ? order.indexOf(simplify(k)) : 100);
  const columns = groupedNames.sort((a, b) => sortValue(a) - sortValue(b) || a.localeCompare(b));
  const groups = [...grouped.values()].sort(
    (a, b) => a.prefix.localeCompare(b.prefix) || Number(a.idx) - Number(b.idx),
  );
  for (const g of groups)
    g.label =
      g.idx && prefixes.size === 1
        ? "L" + g.idx.padStart(2, "0")
        : g.prefix + (g.idx ? "." + g.idx : "");
  return { columns, groups, simplify };
}
function flat(rows) {
  return {
    columns: ["pair"],
    groups: rows.map((row) => ({
      label: row.name + (row.slot ? " · " + row.slot : ""),
      cells: new Map([["pair", row]]),
    })),
    simplify: (k) => k,
  };
}
const shortIssues = {
  "missing-weight": "base",
  "missing-a": "no A",
  "missing-b": "no B",
  overlap: "rules",
  ambiguous: "multi",
  "config-rank": "cfg",
  "outside-targets": "scope",
  "duplicate-target": "twice",
};
function refresh(next = 0) {
  if (!report) return;
  page = next;
  const term = $("search").value.trim().toLowerCase();
  const mode = $("filter").value;
  const rows = report.rows.filter(
    (r) =>
      (mode === "all" || mode === r.status || (mode === "flagged" && r.status !== "fit")) &&
      (r.name + " " + r.slot + " " + r.issues.join(" ")).toLowerCase().includes(term),
  );
  const { groups, columns, simplify } = group(rows);
  const current = groups.slice(12 * page, 12 * (page + 1));
  const visible = current.flatMap((g) => [...g.cells.values()]);
  if (!visible.includes(selected)) selected = visible.find((r) => r.issues.length) || visible[0];
  $("pages").hidden = groups.length <= 12;
  $("prev").disabled = page === 0;
  $("next").disabled = groups.length <= 12 * (page + 1);
  $("count").textContent =
    rows.length +
    " of " +
    report.rows.length +
    " pairs · " +
    (groups.length > 12
      ? "Page " + (page + 1) + " of " + Math.ceil(groups.length / 12)
      : "Select a cell for details");
  const grid = $("grid");
  grid.replaceChildren();
  $("detail").hidden = !visible.length;
  if (!visible.length) {
    grid.append(
      el(
        "p",
        report.rows.length ? "No matching modules." : "No supported linear LoRA pairs found.",
        "note",
      ),
    );
    return;
  }
  const table = el("table"),
    line = el("tr");
  line.append(el("th", current.every((g) => g.idx) ? "Layer" : "Module"));
  for (const col of columns) line.append(el("th", simplify(col)));
  table.append(line);
  for (const g of current) {
    const tr = el("tr"),
      th = el("th", g.label);
    th.scope = "row";
    tr.append(th);
    for (const col of columns) {
      const row = g.cells.get(col),
        td = el("td");
      if (row) {
        const first = row.issues[0];
        const caption = first ? shortIssues[first] || first.split("-").at(-1).slice(0,5) : "r" + row.rank;
        const btn = el(
          "button",
          (row.status === "fit" ? "✓ " : row.status === "review" ? "? " : "× ") + caption,
          row.status,
        );
        btn.title =
          row.name + " " + row.slot + " · " + title[row.status] + " " + row.issues.join(", ");
        btn.setAttribute("aria-label", btn.title);
        btn.setAttribute("aria-pressed", String(row === selected));
        btn.onclick = () => {
          selected = row;
          for (const b of table.querySelectorAll("button"))
            b.setAttribute("aria-pressed", String(b === btn));
          details(row);
          if (matchMedia("(max-width: 930px)").matches)
            $("detail").scrollIntoView({ block: "nearest" });
        };
        td.append(btn);
      } else td.textContent = "·";
      tr.append(td);
    }
    table.append(tr);
  }
  grid.append(table);
  details(selected);
}

function details(r) {
  $("path").textContent = r.name + (r.slot ? " · " + r.slot : "");
  $("state").className = "tag " + r.status;
  $("state").textContent = title[r.status];
  $("raw").textContent = JSON.stringify(r, null, 2);
  $("math").replaceChildren();
  for (const [label, tensor, keys] of [
    ["B · out × r", r.B, ["missing-b", "rank", "output", "b-layout", "b-dtype"]],
    ["A · r × in", r.A, ["missing-a", "rank", "input", "a-layout", "a-dtype"]],
    [
      "Base",
      r.weight,
      ["input", "output", "missing-weight", "weight-layout", "weight-dtype", "ambiguous"],
    ],
  ]) {
    const box = el("div", null, "eq" + (keys.some((k) => r.issues.includes(k)) ? " warn" : ""));
    box.append(
      el("small", label),
      el("strong", fmt(tensor)),
      el(
        "small",
        tensor ? tensor.dtype + (tensor.shard ? " · shard " + tensor.shard : "") : "unresolved",
      ),
    );
    $("math").append(box);
  }
  const messages = {
    input: [
      "Input width differs",
      "A expects " +
        r.A?.shape[1] +
        " features. The base provides " +
        r.weight?.shape[1] +
        ". Check the exact base model and projection.",
    ],
    output: [
      "Output width differs",
      "B produces " +
        r.B?.shape[0] +
        " outputs. The base expects " +
        r.weight?.shape[0] +
        ". Check the projection dimensions.",
    ],
    rank: [
      "A and B disagree on rank",
      "A has " +
        r.A?.shape[0] +
        " rows. B has " +
        r.B?.shape[1] +
        " columns. The two factors cannot multiply.",
    ],
    "missing-a": [
      "Missing A factor",
      "Check that both halves were exported under the same adapter name.",
    ],
    "missing-b": [
      "Missing B factor",
      "Check that both halves were exported under the same adapter name.",
    ],
    "missing-weight": [
      "No matching base weight",
      "Check the shard selection and module name. Suffix guesses are disabled.",
    ],
    ambiguous: [
      "More than one candidate",
      "Both the original key and a PEFT-prefix variant exist. No match was selected.",
    ],
    overlap: [
      "Rank rules disagree",
      "These patterns select different ranks for this layer. Check their order before reloading.",
    ],
    "config-rank": [
      "Unexpected rank",
      "The pair has rank " + r.rank + ". The supplied config specifies " + r.configured?.rank + ".",
    ],
    "duplicate-target": ["Repeated target", "Two pairs bind to this key in the same adapter slot."],
    "outside-targets": [
      "Target list mismatch",
      "This module is absent from the configured target_modules suffixes.",
    ],
  };
  $("diagnosis").replaceChildren();
  function finding(label, body, warn = true) {
    const box = el("div", null, "finding");
    box.append(el("b", label, warn ? "warn" : ""), el("p", body));
    $("diagnosis").append(box);
  }
  if (!r.issues.length)
    finding(
      "Rank " + r.rank + " · dimensions agree",
      "B × A produces the same shape as the selected base matrix. Check model identity and runtime separately.",
      false,
    );
  for (const item of r.issues)
    finding(
      ...(messages[item] || [
        item,
        "This layout or dtype falls outside the standard dense linear check.",
      ]),
    );
  if (r.configured?.matching.length)
    finding(
      "Matching rank rules",
      r.configured.matching.map((m) => m.pattern + " → " + m.rank).join(" / "),
      false,
    );
}
function extras() {
  const box = $("extra");
  box.replaceChildren(el("h2", "Other checks"));
  const labels = {
    "unused-rank-pattern": "Rank patterns with no matching pairs",
    "rank-pattern-unsupported":
      "Rank check skipped because patterns fall outside the supported subset",
    "target-list-unsupported": "Target list check skipped. Supply a list of module suffixes.",
    "unused-targets": "Some configured targets have no observed pairs.",
    "unmodeled-keys": "Unmodeled adapter tensors need separate review.",
    "multiple-slots": "Multiple adapter names detected. Check each slot separately.",
    "no-linear-pairs": "No linear A/B groups found.",
    "unnumbered-shards": "These file names cannot establish shard completeness.",
  };
  const info = el(
    "p",
    "Rank config: " +
      report.inputs.rankCheck +
      " · " +
      report.inputs.baseTensors +
      " base tensors · " +
      report.inputs.adapterTensors +
      " adapter tensors.",
    "note",
  );
  box.append(info);
  for (const item of report.saved.slice(0, 10)) {
    const msg = el("p");
    msg.append(
      el("span", title[item.status], "tag " + item.status),
      document.createTextNode(
        item.tensor.raw +
          " · saved " +
          fmt(item.tensor) +
          " / base " +
          fmt(item.weight) +
          (item.issues.includes("rows")
            ? " · Check vocabulary size or resized embeddings."
            : item.issues.length
              ? " · " + item.issues.join(", ")
              : ""),
      ),
    );
    box.append(msg);
  }
  if (report.saved.length > 10) box.append(el("p", "See JSON for the other saved tensors."));
  for (const item of report.warnings) box.append(el("p", labels[item] || item, "review"));
  for (const [label, entries] of [
    ["Other tensor keys", report.unknown],
    ["Unused target names", report.unusedTargets],
    ["Unused rank rules", report.unusedRules],
  ]) {
    if (!entries.length) continue;
    const group = el("details");
    group.append(
      el("summary", label + " (" + entries.length + ")"),
      el("pre", entries.slice(0, 100).join("\n") + (entries.length > 100 ? "\nMore in JSON." : "")),
    );
    box.append(group);
  }
}
$("broken").onclick = $("reset").onclick = () => start(true);
$("correct").onclick = () => start(true, true);
$("search").oninput = $("filter").onchange = () => refresh();
$("prev").onclick = () => refresh(page - 1);
$("next").onclick = () => refresh(page + 1);
$("download").onclick = () => {
  if (!report) return;
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
  );
  const a = el("a");
  a.download = "lora-fit-map.json";
  a.href = url;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
start(true);
