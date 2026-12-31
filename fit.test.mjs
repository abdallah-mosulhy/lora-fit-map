import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { inspect, readBlob, checkShardNames, parseConfig } from "./api.mjs";
import { sample, fixtureBytes } from "./sample.mjs";
const f = (...shape) => ({ dtype: "F16", shape });
const header = (data, name = "model.safetensors") => ({
  tensors: new Map(Object.entries(data)),
  name,
  bytesRead: 90,
});
const base = { "model.layers.2.q_proj.weight": f(256, 1024) };
const k = "base_model.model.model.layers.2.q_proj";
const pair = (key = k, slot = "") => ({
  [key + ".lora_A" + slot + ".weight"]: f(8, 1024),
  [key + ".lora_B" + slot + ".weight"]: f(256, 8),
});
const analyze = (a = pair(), b = base, config = null) => inspect(header(a), [header(b)], config);

test("binds one prefix, keeping the model component", () => {
  const result = analyze();
  assert.equal(result.clean, true);
  assert.equal(result.rows[0].weight.key, Object.keys(base)[0]);
  assert.equal(result.inputs.rankCheck, "omitted");
});
test("does not guess by suffix when the layer index is different", () => {
  const r = analyze(pair(k.replace(".2.", ".3.")));
  assert.deepEqual(r.rows[0].issues, ["missing-weight"]);
});
test("ambiguity between exact and stripped key", () => {
  const r = analyze(pair(), { ...base, [k + ".weight"]: f(256, 1024) });
  assert.equal(r.rows[0].weight, null);
  assert.deepEqual(r.rows[0].issues, ["ambiguous"]);
  assert.equal(r.clean, false);
});
test("slot names cannot cross-pair", () => {
  const [a] = Object.entries(pair(k, ".test"));
  const b = Object.entries(pair(k, ".default"))[1];
  const r = analyze(Object.fromEntries([a, b]));
  assert.equal(r.summary.mismatch, 2);
  assert.ok(r.warnings.includes("multiple-slots"));
  assert.equal(analyze(pair(k, ".default")).clean, true);
});
test("duplicate bound targets are reviewed", () => {
  const r = analyze({ ...pair(), ...pair("model.layers.2.q_proj") });
  assert.equal(r.summary.review, 2);
});
test("overlapping rules preserve both possibilities independent of insertion order", () => {
  for (const patterns of [
    [
      ["q_proj", 4],
      ["2.q_proj", 8],
    ],
    [
      ["2.q_proj", 8],
      ["q_proj", 4],
    ],
  ]) {
    const r = analyze(pair(), base, { r: 8, rank_pattern: Object.fromEntries(patterns) });
    assert.equal(r.rows[0].configured.rank, null);
    assert.equal(r.rows[0].configured.matching.length, 2);
    assert.deepEqual(r.rows[0].issues, ["overlap"]);
  }
});
test("checks literal escaped periods and default rank", () => {
  assert.equal(analyze(pair(), base, { r: 2, rank_pattern: { "2\\.q_proj": 8 } }).clean, true);
  assert.deepEqual(analyze(pair(), base, { r: 4 }).rows[0].issues, ["config-rank"]);
});
test("does not treat unsupported rules as default rank", () => {
  const r = analyze(pair(), base, { r: 4, rank_pattern: { "model.*": 8 } });
  assert.deepEqual(r.warnings, ["rank-pattern-unsupported"]);
  assert.equal(r.rows[0].configured, null);
  assert.equal(r.clean, false);
});
test("target suffix needs a component boundary", () => {
  const r = analyze(pair(), base, { r: 8, target_modules: ["proj"], rank_pattern: { k_proj: 4 } });
  assert.deepEqual(r.unusedRules, ["k_proj"]);
  assert.deepEqual(r.unusedTargets, ["proj"]);
  assert.deepEqual(r.rows[0].issues, ["outside-targets"]);
});
test("rejects unsupported config layouts", () => {
  for (const cfg of [
    { r: 8, fan_in_fan_out: true },
    { r: 4, use_dora: true },
    { r: -2 },
    { r: 2, peft_type: "IA3" },
    { r: 2, rank_pattern: { q_proj: 0 } },
  ])
    assert.throws(() => analyze(pair(), base, cfg));
});
test("reject duplicate config keys", () => {
  assert.throws(() => parseConfig('{"r":2,"r":4}'), /Duplicate/);
});
test("other adapter keys are reported", () => {
  const r = analyze({ unrecognized: f(8) });
  assert.deepEqual(r.unknown, ["unrecognized"]);
  assert.ok(r.warnings.includes("no-linear-pairs"));
  assert.equal(r.clean, false);
});
test("saved rows, saved widths and unchanged shapes are separate", () => {
  const r = analyze(
    {
      ...pair(),
      "lm_head.modules_to_save.default.weight": f(512, 8),
      "wte.weight": f(128, 12),
      "embed_tokens.weight": f(32, 8),
    },
    {
      ...base,
      "lm_head.weight": f(510, 8),
      "wte.weight": f(128, 8),
      "embed_tokens.weight": f(32, 8),
    },
  );
  assert.equal(r.clean, false);
  assert.deepEqual(
    r.saved.map((v) => v.issues),
    [["rows"], ["saved-width"], []],
  );
  assert.equal(r.summary.fit, 1);
});
test("rejects mixed, incomplete and repeated shard names", () => {
  assert.equal(
    checkShardNames(["a-00002-of-00002.safetensors", "a-00001-of-00002.safetensors"]),
    true,
  );
  for (const group of [
    [],
    ["a-00002-of-00002.safetensors"],
    ["a-00000-of-00001.safetensors"],
    ["a-00001-of-00002.safetensors", "b-00002-of-00002.safetensors"],
    ["a", "a"],
  ])
    assert.throws(() => checkShardNames(group));
});
test("duplicate base keys are rejected instead of replacing a weight", () => {
  assert.throws(
    () => inspect(header(pair()), [header(base, "a"), header(base, "b")]),
    /Duplicate tensor/,
  );
});
test("reports 1-based shard position", () => {
  const r = inspect(header(pair()), [
    header({ unused: f(3) }, "weights-00001-of-00002.safetensors"),
    header(base, "weights-00002-of-00002.safetensors"),
  ]);
  assert.equal(r.rows[0].weight.shard, 2);
  assert.equal(r.clean, true);
});
test("tiny synthetic files exercise all example states", async () => {
  for (const fixed of [true, false]) {
    const s = sample(fixed);
    const r = inspect(
      await readBlob(new Blob([s.adapter])),
      [{ name: "test", ...(await readBlob(new Blob([s.base]))) }],
      s.config,
    );
    assert.deepEqual(
      r.summary,
      fixed ? { fit: 24, mismatch: 0, review: 0 } : { fit: 20, mismatch: 3, review: 1 },
    );
    assert.equal(r.clean, fixed);
  }
});
const cli = (...args) => spawnSync(process.execPath, ["cli.mjs", ...args], { encoding: "utf8" });
test("CLI contract for pass, mismatch and invalid invocation", () => {
  const mismatched = cli("--demo", "--json", "--check");
  assert.equal(mismatched.status, 1);
  assert.equal(JSON.parse(mismatched.stdout).summary.fit, 20);
  assert.equal(cli("--demo", "--check", "--fixed").status, 0);
  assert.equal(cli("--fixed").status, 2);
});
test("on-disk CLI uses supplied headers and config without leaking file paths", () => {
  const dir = mkdtempSync(join(tmpdir(), "fit-"));
  try {
    const paths = ["adapter.safetensors", "model.safetensors", "adapter_config.json"].map((v) =>
      join(dir, v),
    );
    writeFileSync(
      paths[0],
      fixtureBytes([
        ["x.lora_A.weight", [2, 8]],
        ["x.lora_B.weight", [4, 2]],
      ]),
    );
    writeFileSync(paths[1], fixtureBytes([["x.weight", [4, 8]]]));
    writeFileSync(paths[2], '{"r":2}');
    const run = cli("--check", "--json", "--config", paths[2], paths[0], paths[1]);
    assert.equal(run.status, 0, run.stderr);
    assert.equal(JSON.parse(run.stdout).clean, true);
    assert.ok(!run.stdout.includes("adapter.safetensors"));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
