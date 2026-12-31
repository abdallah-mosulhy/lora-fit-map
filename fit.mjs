import { checkLinear } from "./linear.mjs";
import { rejectDuplicates } from "./headers.mjs";

const prefix = "base_model.model.";
const keyOrder = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
const object = (v) => v && typeof v === "object" && !Array.isArray(v);
const positive = (value) => Number.isSafeInteger(value) && value > 0;
export const MAX_CONFIG = 1024 * 1024;
export const MAX_TOTAL = 64 * 1024 * 1024;

export function parseConfig(text) {
  if (typeof text !== "string" || text.length > MAX_CONFIG) throw Error("Config exceeds 1 MiB");
  const config = JSON.parse(text);
  if (!object(config)) throw Error("Expected an adapter configuration object");
  rejectDuplicates(text);
  return config;
}

function rankRules(config, warnings) {
  if (!config) return null;
  if (!object(config)) throw Error("Expected adapter_config.json");
  if (config.peft_type !== undefined && config.peft_type !== "LORA")
    throw Error("Only PEFT LORA is supported");
  if (
    config.fan_in_fan_out ||
    config.use_dora ||
    config.use_qalora ||
    config.target_parameters?.length
  )
    throw Error("Unsupported adapter layout. Use standard dense linear LoRA.");
  if (!positive(config.r)) throw Error("Expected a positive integer r in adapter_config.json");
  if (config.rank_pattern != null && !object(config.rank_pattern))
    throw Error("Invalid rank_pattern");
  const rules = Object.entries(config.rank_pattern ?? {});
  if (rules.length > 256) throw Error("Too many rank rules (limit 256)");
  const compiled = [];
  for (const [pattern, value] of rules) {
    if (!positive(value)) throw Error("Invalid rank_pattern value");
    // No config-supplied regex execution. Interpret only fixed-width names,
    // escaped periods and single-character dots at a component boundary.
    if (pattern.length > 256 || !/^(?:[A-Za-z0-9_.-]|\\\.)+$/.test(pattern)) {
      warnings.push("rank-pattern-unsupported");
      return null;
    }
    const tokens = pattern.match(/\\\.|./g);
    compiled.push({ pattern, value, tokens, hits: 0 });
  }
  return { fallback: config.r, compiled };
}
function expected(name, rules) {
  const matching = [];
  for (const rule of rules.compiled) {
    const at = name.length - rule.tokens.length;
    if (at < 0 || (at > 0 && name[at - 1] !== ".")) continue;
    if (
      rule.tokens.every((x, i) =>
        x === "." ? !/[\r\n]/.test(name[at + i]) : name[at + i] === (x === "\\." ? "." : x),
      )
    ) {
      rule.hits++;
      matching.push({ pattern: rule.pattern, rank: rule.value });
    }
  }
  const values = [...new Set(matching.map((x) => x.rank))];
  return {
    rank: values.length === 0 ? rules.fallback : values.length === 1 ? values[0] : null,
    matching,
  };
}

export function checkShardNames(names) {
  if (!names.length || names.length > 512) throw Error("Pick 1 to 512 base files");
  if (new Set(names).size !== names.length) throw Error("Duplicate base filenames");
  const parts = names.map((n) => /^(.*)-(\d{5})-of-(\d{5})\.safetensors$/.exec(n));
  if (!parts.some(Boolean)) return false;
  const first = parts.find(Boolean);
  if (
    parts.some((p) => !p || p[1] !== first[1] || p[3] !== first[3] || +p[2] < 1 || +p[2] > +p[3]) ||
    names.length !== +first[3]
  )
    throw Error("Incomplete or mixed numbered base shards. Select every file from one model.");
  return true;
}

function indexWeights(shards) {
  const base = new Map();
  for (const [number, shard] of shards.entries()) {
    for (const [name, tensor] of shard.tensors) {
      if (base.has(name)) throw Error("Duplicate tensor name across base files: " + name);
      if (base.size >= 250000) throw Error("Base exceeds 250,000 tensors");
      base.set(name, { ...tensor, shard: number + 1, key: name });
    }
  }
  if (!base.size) throw Error("No base tensors");
  return base;
}

function bind(raw, base) {
  const names = [raw];
  if (raw.startsWith(prefix)) names.push(raw.slice(prefix.length));
  const candidates = names.map((n) => n + ".weight").filter((k) => base.has(k));
  if (candidates.length === 1) return { weight: base.get(candidates[0]), candidates };
  return { weight: null, candidates };
}

function splitAdapter(tensors) {
  const groups = new Map(),
    extras = [],
    unknown = [];
  for (const [key, tensor] of tensors) {
    const hit = /^(.+)\.lora_([AB])(?:\.([^.]+))?\.weight$/.exec(key);
    if (hit) {
      const [, raw, side, slot = ""] = hit;
      const id = JSON.stringify([raw, slot]);
      const pair = groups.get(id) ?? { raw, slot };
      pair[side] = { key, ...tensor };
      groups.set(id, pair);
      continue;
    }
    const stored = /^(.+)\.modules_to_save\.[^.]+\.weight$/.exec(key);
    const common = /^((?:.*\.)?(?:lm_head|embed_tokens|word_embeddings|wte))\.weight$/.exec(key);
    if (stored || common) extras.push({ raw: (stored || common)[1], key, ...tensor });
    else unknown.push(key);
  }
  return { groups: [...groups.values()], extras, unknown: unknown.sort(keyOrder) };
}

function status(issues) {
  if (!issues.length) return "fit";
  if (
    issues.some(
      (s) =>
        s.endsWith("-layout") ||
        s.endsWith("-dtype") ||
        s === "ambiguous" ||
        s === "overlap" ||
        s === "duplicate-target",
    )
  )
    return "review";
  return "mismatch";
}

export function inspect(adapter, shards, config = null) {
  const numbered = checkShardNames(shards.map((s) => s.name));
  const bytesRead = [adapter, ...shards].reduce((n, s) => n + s.bytesRead, 0);
  if (bytesRead > MAX_TOTAL) throw Error("Combined headers exceed 64 MiB");
  const base = indexWeights(shards);
  const { groups, extras, unknown } = splitAdapter(adapter.tensors);
  const warnings = [];
  if (!numbered && shards.length > 1) warnings.push("unnumbered-shards");
  if (groups.length > 25000) throw Error("Adapter exceeds 25,000 linear groups");
  if (!groups.length) warnings.push("no-linear-pairs");
  if (unknown.length) warnings.push("unmodeled-keys");
  if (new Set(groups.map((g) => g.slot)).size > 1) warnings.push("multiple-slots");
  const rules = rankRules(config, warnings);
  const targets = config?.target_modules;
  let targetSet = null;
  if (
    Array.isArray(targets) &&
    targets.length &&
    targets.length <= 256 &&
    targets.every((t) => typeof t === "string" && t.length > 0 && t.length <= 256)
  ) {
    targetSet = new Set(targets);
  } else if (targets != null) warnings.push("target-list-unsupported");
  const seenTargets = new Set();
  const rows = [];
  const bound = new Map();
  for (const { raw, slot, A, B } of groups) {
    const { weight, candidates } = bind(raw, base);
    const name = raw.startsWith(prefix) ? raw.slice(prefix.length) : raw;
    const check = checkLinear(A, B, weight);
    const issues = check.issues.map((s) =>
      s === "missing-weight" && candidates.length > 1 ? "ambiguous" : s,
    );
    const configured = rules ? expected(name, rules) : null;
    if (configured) {
      if (configured.rank === null) issues.push("overlap");
      else if (check.rank !== null && configured.rank !== check.rank) issues.push("config-rank");
    }
    const selected = targetSet
      ? [...targetSet].filter((t) => name === t || name.endsWith("." + t))
      : null;
    if (selected) {
      if (!selected.length) issues.push("outside-targets");
      for (const t of selected) seenTargets.add(t);
    }
    const row = {
      name,
      slot,
      selected,
      A: A ?? null,
      B: B ?? null,
      weight,
      candidates,
      ...check,
      issues,
      configured,
    };
    if (weight) {
      const id = JSON.stringify([weight.key, slot]);
      if (bound.has(id)) {
        const prev = bound.get(id);
        if (!prev.issues.includes("duplicate-target")) prev.issues.push("duplicate-target");
        row.issues.push("duplicate-target");
      } else bound.set(id, row);
    }
    rows.push(row);
  }
  rows.sort((a, b) => keyOrder(a.name, b.name) || keyOrder(a.slot, b.slot));
  for (const row of rows) row.status = status(row.issues);
  const saved = extras.map((tensor) => {
    const { weight, candidates } = bind(tensor.raw, base);
    const issues = [];
    if (!weight) issues.push(candidates.length ? "ambiguous" : "missing-weight");
    else if (weight.shape.length !== 2 || tensor.shape.length !== 2) issues.push("saved-layout");
    else if (weight.shape[1] === tensor.shape[1] && weight.shape[0] !== tensor.shape[0])
      issues.push("rows");
    else if (weight.shape[1] !== tensor.shape[1]) issues.push("saved-width");
    return { tensor, weight, candidates, issues, status: status(issues) };
  });
  const unusedTargets = targetSet ? [...targetSet].filter((t) => !seenTargets.has(t)) : [];
  if (unusedTargets.length) warnings.push("unused-targets");
  const unusedRules = rules ? rules.compiled.filter((r) => !r.hits).map((r) => r.pattern) : [];
  if (unusedRules.length) warnings.push("unused-rank-pattern");
  const summary = { fit: 0, review: 0, mismatch: 0 };
  for (const row of rows) summary[row.status]++;
  const clean =
    !warnings.length &&
    rows.length > 0 &&
    rows.every((r) => r.status === "fit") &&
    saved.every((t) => t.status === "fit");
  return {
    version: 1,
    clean,
    summary,
    rows,
    saved,
    unknown,
    warnings,
    unusedRules,
    unusedTargets,
    inputs: {
      files: shards.length + 1,
      numbered,
      bytesRead,
      baseTensors: base.size,
      adapterTensors: adapter.tensors.size,
      rankCheck: rules ? "checked" : config ? "unsupported" : "omitted",
    },
  };
}
