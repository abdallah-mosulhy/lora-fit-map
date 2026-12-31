import assert from "node:assert/strict";
import { test } from "node:test";
import { checkLinear } from "./linear.mjs";
const f = (rows, cols) => ({ shape: [rows, cols], dtype: "F16" });
test("rectangular projection maps [rank,in] and [out,rank] to [out,in]", () => {
  assert.deepEqual(checkLinear(f(8, 768), f(192, 8), f(192, 768)), {
    issues: [],
    rank: 8,
    implied: [192, 768],
  });
});
test("rank, input and output mismatches are independent", () => {
  assert.deepEqual(checkLinear(f(8, 768), f(192, 16), f(768, 192)).issues, [
    "rank",
    "input",
    "output",
  ]);
});
test("unsupported layouts and absent halves yield explicit issues", () => {
  assert.deepEqual(checkLinear(undefined, f(45, 8), { shape: [5, 9, 2], dtype: "U8" }).issues, [
    "missing-a",
    "weight-layout",
    "weight-dtype",
  ]);
});
