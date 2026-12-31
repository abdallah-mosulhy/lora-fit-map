#!/usr/bin/env node
import { open } from "node:fs/promises";
import { basename } from "node:path";
import { readHeader, readBlob } from "./headers.mjs";
import { inspect, parseConfig, MAX_CONFIG, MAX_TOTAL, checkShardNames } from "./fit.mjs";
import { sample } from "./sample.mjs";

const usage =
  "lora-fit-map [--json] [--check] [--config adapter_config.json] ADAPTER BASE [SHARD ...]\n" +
  "lora-fit-map --demo [--fixed] [--json] [--check]";

async function local(path, fn) {
  const fh = await open(path, "r");
  try {
    const info = await fh.stat();
    if (!info.isFile()) throw Error("Expected a regular file");
    return await fn(info.size, async (position, length) => {
      const bytes = new Uint8Array(length);
      let got = 0;
      while (got < length) {
        const { bytesRead } = await fh.read(bytes, got, length - got, position + got);
        if (!bytesRead) throw Error("Truncated read");
        got += bytesRead;
      }
      return bytes;
    });
  } finally {
    await fh.close();
  }
}
function options(argv) {
  const files = [],
    flags = new Set();
  let config = null,
    literal = false;
  for (let i = 0; i < argv.length; i++) {
    const v = argv[i];
    if (literal || !v.startsWith("-")) files.push(v);
    else if (v === "--") literal = true;
    else if (v === "--config" && argv[i + 1] && !config) config = argv[++i];
    else if (["--check", "--demo", "--fixed", "--json", "--help"].includes(v)) flags.add(v);
    else throw Error("Invalid argument " + v + "\n" + usage);
  }
  if (flags.has("--help")) return null;
  if (flags.has("--demo") ? files.length || config : files.length < 2 || flags.has("--fixed"))
    throw Error(usage);
  return {
    files,
    config,
    demo: flags.has("--demo"),
    fixed: flags.has("--fixed"),
    json: flags.has("--json"),
    check: flags.has("--check"),
  };
}
async function analyze(op) {
  if (op.demo) {
    const f = sample(op.fixed);
    return inspect(
      await readBlob(new Blob([f.adapter])),
      [{ name: "model.safetensors", ...(await readBlob(new Blob([f.base]))) }],
      f.config,
    );
  }
  const [adapter, ...paths] = op.files;
  checkShardNames(paths.map((p) => basename(p)));
  const config = op.config
    ? await local(op.config, async (size, read) => {
        if (size > MAX_CONFIG) throw Error("Config exceeds 1 MiB");
        return parseConfig(new TextDecoder("utf-8", { fatal: true }).decode(await read(0, size)));
      })
    : null;
  const a = await local(adapter, readHeader);
  let total = a.bytesRead;
  const shards = [];
  for (const path of paths) {
    const part = await local(path, readHeader);
    total += part.bytesRead;
    if (total > MAX_TOTAL) throw Error("Combined headers exceed 64 MiB");
    shards.push({ ...part, name: basename(path) });
  }
  return inspect(a, shards, config);
}
function render(report) {
  const { fit, mismatch, review } = report.summary;
  const lines = [
    "Linear pairs: " + fit + " shape fit / " + mismatch + " mismatch / " + review + " review",
    "Read " +
      report.inputs.bytesRead +
      " header bytes across " +
      report.inputs.files +
      " tensor files. Rank config: " +
      report.inputs.rankCheck +
      ".",
  ];
  const size = (t) => (t ? t.shape.join("x") : "-");
  for (const r of report.rows.filter((r) => r.issues.length)) {
    lines.push(
      "  " +
        JSON.stringify(r.name) +
        (r.slot ? " slot " + JSON.stringify(r.slot) : "") +
        "  A " +
        size(r.A) +
        " B " +
        size(r.B) +
        " base " +
        size(r.weight) +
        "  " +
        r.issues.join(", ") +
        (r.configured?.rank ? " (expected rank " + r.configured.rank + ")" : ""),
    );
  }
  for (const r of report.saved)
    lines.push(
      "  saved " +
        JSON.stringify(r.tensor.raw) +
        " " +
        size(r.tensor) +
        " / " +
        size(r.weight) +
        " " +
        (r.issues.join(", ") || "shape fit"),
    );
  if (report.warnings.length) lines.push("Review: " + report.warnings.join(", "));
  lines.push("Shape evidence only. Use --json for all keys and rule matches.");
  return lines.join("\n");
}

try {
  const op = options(process.argv.slice(2));
  if (!op) console.log(usage);
  else {
    const report = await analyze(op);
    console.log(op.json ? JSON.stringify(report) : render(report));
    if (op.check && !report.clean) process.exitCode = 1;
  }
} catch (err) {
  console.error("lora-fit-map: " + JSON.stringify(err.message));
  process.exitCode = 2;
}
