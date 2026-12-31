// Deliberately tiny matrices. Files contain zeros and have no model behavior.
export function fixtureBytes(entries) {
  const header = Object.create(null);
  let offset = 0;
  for (const [name, shape] of entries) {
    const end = offset + shape.reduce((a, v) => a * v, 4);
    header[name] = { dtype: "F32", shape, data_offsets: [offset, end] };
    offset = end;
  }
  const bytes = new TextEncoder().encode(JSON.stringify(header));
  const padded = Math.ceil(bytes.length / 8) * 8;
  const out = new Uint8Array(8 + padded + offset);
  new DataView(out.buffer).setBigUint64(0, BigInt(padded), true);
  out.fill(32, 8, 8 + padded);
  out.set(bytes, 8);
  return out;
}

export function sample(fixed = false) {
  const base = [],
    adapter = [];
  const config = {
    peft_type: "LORA",
    r: 4,
    rank_pattern: { "model.layers.3.self_attn.v_proj": 2 },
    target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"],
  };
  if (!fixed) config.rank_pattern.v_proj = 4;
  for (let i = 0; i < 6; i++) {
    for (const label of config.target_modules) {
      const root = "model.layers." + i + ".self_attn." + label;
      const key = "base_model.model." + root;
      const output = label === "k_proj" || label === "v_proj" ? 16 : 32;
      const rank = i === 3 && label === "v_proj" ? 2 : 4;
      if (fixed || i !== 4 || label !== "o_proj") base.push([root + ".weight", [output, 32]]);
      adapter.push([
        key + ".lora_A.weight",
        [rank, !fixed && label === "k_proj" && i === 1 ? 24 : 32],
      ]);
      adapter.push([
        key + ".lora_B.weight",
        [output, !fixed && label === "q_proj" && i === 2 ? 8 : rank],
      ]);
    }
  }
  base.push(["model.embed_tokens.weight", [100, 32]]);
  adapter.push(["base_model.model.model.embed_tokens.weight", [fixed ? 100 : 104, 32]]);
  return { base: fixtureBytes(base), adapter: fixtureBytes(adapter), config };
}
