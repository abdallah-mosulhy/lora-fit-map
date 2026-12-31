// Read only the prefix and declared header from a local Blob or a range reader.
export const MAX_HEADER = 16 * 1024 * 1024;
const sizes = new Map(
  Object.entries({
    BOOL: 1,
    I8: 1,
    U8: 1,
    F8_E4M3: 1,
    F8_E5M2: 1,
    F8_E8M0: 1,
    I16: 2,
    U16: 2,
    F16: 2,
    BF16: 2,
    I32: 4,
    U32: 4,
    F32: 4,
    I64: 8,
    U64: 8,
    F64: 8,
    C64: 8,
  }),
);
const uint = (n) => Number.isSafeInteger(n) && n >= 0;

// JSON.parse keeps only the final occurrence of a key. Check decoded object
// member names first, including escape-equivalent names. Grammar is checked
// by JSON.parse, and no weight bytes enter this parser.
export function rejectDuplicates(text) {
  const stack = [];
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === "{") {
      if (stack.length >= 64) throw Error("JSON nesting limit");
      stack.push(new Set());
    }
    if (ch === "}") stack.pop();
    if (ch !== '"') continue;
    const start = i;
    for (i++; i < text.length && text[i] !== '"'; i++) {
      if (text[i] === "\\") i++;
    }
    let next = i + 1;
    while (next < text.length && /\s/.test(text[next])) next++;
    if (text[next] !== ":") continue;
    const key = JSON.parse(text.slice(start, i + 1));
    const keys = stack.at(-1);
    if (keys.has(key)) throw Error("Duplicate header key");
    keys.add(key);
  }
}

export async function readHeader(size, read) {
  if (!uint(size) || size < 10) throw Error("Missing safetensors header");
  const prefix = await read(0, 8);
  if (!(prefix instanceof Uint8Array) || prefix.byteLength !== 8) throw Error("Short prefix read");
  const length = Number(new DataView(prefix.buffer, prefix.byteOffset, 8).getBigUint64(0, true));
  if (!uint(length) || length < 2 || length > MAX_HEADER || length > size - 8)
    throw Error("Invalid header length or over 16 MiB");
  const bytes = await read(8, length);
  if (!(bytes instanceof Uint8Array) || bytes.byteLength !== length || bytes[0] !== 123)
    throw Error("Invalid header bytes");
  const text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  const object = JSON.parse(text);
  rejectDuplicates(text);
  const tensors = new Map();
  const intervals = [];
  for (const [name, tensor] of Object.entries(object)) {
    if (name === "__metadata__") {
      if (
        !tensor ||
        typeof tensor !== "object" ||
        Array.isArray(tensor) ||
        !Object.values(tensor).every((v) => typeof v === "string")
      )
        throw Error("Invalid metadata");
      continue;
    }
    if (!name || name.length > 2048 || tensors.size >= 100000)
      throw Error("Invalid tensor name or too many tensors");
    const { shape, dtype, data_offsets: range } = tensor ?? {};
    if (!Array.isArray(shape) || !shape.every(uint) || shape.length > 32)
      throw Error("Invalid tensor shape");
    if (!Array.isArray(range) || range.length !== 2 || !range.every(uint) || range[0] > range[1])
      throw Error("Invalid data offsets");
    if (!sizes.has(dtype))
      throw Error(
        "Unsupported tensor dtype: " + (typeof dtype === "string" ? dtype.slice(0, 32) : "?"),
      );
    const expected = shape.reduce((acc, value) => acc * value, sizes.get(dtype));
    if (!uint(expected) || expected !== range[1] - range[0])
      throw Error("Shape disagrees with byte count");
    intervals.push(range);
    tensors.set(name, { shape, dtype });
  }
  intervals.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let cursor = 0;
  for (const [start, end] of intervals) {
    if (start !== cursor) throw Error("Overlapping regions or gap");
    cursor = end;
  }
  if (cursor !== size - length - 8) throw Error("Unexpected weight region length");
  return { tensors, bytesRead: 8 + length };
}

export const readBlob = (blob) =>
  readHeader(
    blob.size,
    async (offset, length) =>
      new Uint8Array(await blob.slice(offset, offset + length).arrayBuffer()),
  );
