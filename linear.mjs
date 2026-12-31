// Conventional, dense PyTorch linear layers only. No coercion or transposition.
export function checkLinear(a, b, weight) {
  const issues = [];
  if (!a) issues.push("missing-a");
  if (!b) issues.push("missing-b");
  if (!weight) issues.push("missing-weight");
  for (const [key, tensor] of Object.entries({ a, b, weight })) {
    if (!tensor) continue;
    if (tensor.shape.length !== 2 || !tensor.shape.every((dim) => dim > 0))
      issues.push(key + "-layout");
    if (!["F16", "BF16", "F32", "F64"].includes(tensor.dtype)) issues.push(key + "-dtype");
  }
  const matrix = (tensor) => tensor?.shape.length === 2 && tensor.shape.every((dim) => dim > 0);
  if (matrix(a) && matrix(b) && a.shape[0] !== b.shape[1]) issues.push("rank");
  if (matrix(weight) && matrix(a) && weight.shape[1] !== a.shape[1]) issues.push("input");
  if (matrix(weight) && matrix(b) && weight.shape[0] !== b.shape[0]) issues.push("output");
  return {
    issues,
    rank: matrix(a) && matrix(b) && a.shape[0] === b.shape[1] ? a.shape[0] : null,
    implied: matrix(a) && matrix(b) ? [b.shape[0], a.shape[1]] : null,
  };
}
