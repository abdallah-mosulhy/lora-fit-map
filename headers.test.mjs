import { test } from "node:test";
import assert from "node:assert/strict";
import { MAX_HEADER, readHeader, readBlob } from "./headers.mjs";

function header(text) {
  const encoded = new TextEncoder().encode(text);
  const bytes = new Uint8Array(8 + encoded.length);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(encoded.length), true);
  bytes.set(encoded, 8);
  return bytes;
}
const tensor = { shape: [2, 4], dtype: "F16", data_offsets: [0, 16] };
const blob = (value, bytes = 16) =>
  new Blob([header(JSON.stringify(value)), new Uint8Array(bytes)]);

test("a 32 GiB weight needs exactly two short reads", async () => {
  const size = 2 ** 35;
  const bytes = header(
    JSON.stringify({
      weight: { shape: [2 ** 17, 2 ** 17], dtype: "BF16", data_offsets: [0, size] },
    }),
  );
  const requests = [];
  const out = await readHeader(bytes.length + size, (o, n) => {
    requests.push([o, n]);
    assert.ok(o + n <= bytes.length);
    return bytes.subarray(o, o + n);
  });
  assert.deepEqual(requests, [
    [0, 8],
    [8, bytes.length - 8],
  ]);
  assert.equal(out.bytesRead, bytes.length);
  assert.equal(out.tensors.get("weight").dtype, "BF16");
});

test("escaped duplicate names fail", async () => {
  const data = JSON.stringify(tensor);
  const encoded = header('{"A":' + data + ',"\\u0041":' + data + "}");
  await assert.rejects(readBlob(new Blob([encoded, new Uint8Array(16)])), /Duplicate/);
});
test("metadata is discarded and exotic names stay intact", async () => {
  const name = 'a"{}\\:ع';
  const out = await readBlob(blob({ [name]: tensor, __metadata__: { note: '{ "x": ' } }));
  assert.deepEqual([...out.tensors.keys()], [name]);
});
test("refuses claimed sizes before allocating a header", async () => {
  const bytes = new Uint8Array(8);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(MAX_HEADER + 1), true);
  let count = 0;
  await assert.rejects(
    readHeader(2 ** 30, () => {
      count++;
      return bytes;
    }),
    /16 MiB/,
  );
  assert.equal(count, 1);
});
test("rejects length and layout errors", async () => {
  await assert.rejects(readBlob(blob({ x: tensor }, 17)), /length/);
  await assert.rejects(readBlob(blob({ x: tensor, y: tensor })), /Overlapping/);
  await assert.rejects(readBlob(blob({ x: { ...tensor, shape: [3, 4] } })), /Shape/);
  await assert.rejects(readBlob(blob({ x: { ...tensor, dtype: "unknown" } })), /Unsupported/);
});
