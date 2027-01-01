# LoRA Fit Map · PEFT adapter and Safetensors shape checks

**Find the layer that does not fit before loading a model.** Compare a PEFT LoRA adapter with local Safetensors shards in a browser or in CI. The inspector reads the length prefix and header of each tensor file. Weights stay on disk.

[Open the live inspector](https://abdallah-mosulhy.github.io/lora-fit-map/) · [Offline HTML](https://github.com/abdallah-mosulhy/lora-fit-map/releases/download/v1.0.0/lora-fit-map.html) · [CLI package](https://github.com/abdallah-mosulhy/lora-fit-map/releases/download/v1.0.0/lora-fit-map-1.0.0.tgz) · [العربية](README.ar.md) · [More examples](https://abdallah-mosulhy.github.io/kitfold-html/examples.html)

[![L01 / k_proj → Compare input widths → Shape mismatch](walkthrough.gif)](https://abdallah-mosulhy.github.io/lora-fit-map/)

<details>
<summary>View the original still image</summary>

[![Projection grid with twenty matching shapes, three mismatches and one rank rule conflict. The selected input is 24 features wide but the base expects 32.](preview.png)](https://abdallah-mosulhy.github.io/lora-fit-map/)

</details>

## Try it without a checkpoint

The lab starts with tiny generated files containing zeros. Select **L01 / k_proj** to see a wrong input width, then **L03 / v_proj** for two rank rules that disagree. **Matching example** repairs the synthetic inputs. The examples never touch your files.

To inspect your own files, choose one `adapter_model.safetensors`, all the base model's `.safetensors` shards and optionally `adapter_config.json`. Use **Flagged only** or search by module, slot or issue code. Select a cell for exact keys and dimensions. Check **Other checks** for saved embedding shapes and unknown tensors.

The single HTML file runs without installation or a network connection. The app does not upload inputs, request model access or load checkpoint code. Exports contain tensor keys, adapter slot names, dimensions, types, matching configuration rules and shard positions. Review exported reports before sharing them.

## Command line

Node 20+ with no runtime dependencies. Install from the release, or run `node cli.mjs --demo` from a checkout.

```sh
npm install -D https://github.com/abdallah-mosulhy/lora-fit-map/releases/download/v1.0.0/lora-fit-map-1.0.0.tgz
npx --no-install lora-fit-map --demo
npx --no-install lora-fit-map --demo --fixed --check
```

```sh
npx --no-install lora-fit-map --config adapter_config.json --check --json \
  adapter_model.safetensors model-00001-of-00002.safetensors model-00002-of-00002.safetensors > report.json
```

Supply all base files as separate arguments in one invocation. A shell that expands globs can pass `model-*.safetensors`. No directory traversal, remote lookup or tensor deserialization. `--json` emits the complete versioned report to stdout. Human output focuses on exceptions.

| Exit | Meaning |
| --- | --- |
| 0 | Inspection completed. With `--check`, no problems were detected within the checked scope. |
| 1 | `--check` found a mismatch, review item, unmodeled tensor, unverified shard group or no linear pairs. |
| 2 | Invalid input, unsupported adapter layout, incomplete numbered set or read error. |

## What a cell means

For a standard dense linear projection, the adapter update has shape **B × A**.

| Tensor | Expected axes | Example |
| --- | --- | --- |
| B | output × rank | 16 × 4 |
| A | rank × input | 4 × 24 |
| Base weight | output × input | 16 × 32 |

The two factors agree on rank 4, but the update is 16 × 24. The input width differs by 8. The inspector checks both rank axes, both base axes and the configured rank separately. A match only establishes shape agreement for that pair. It cannot confirm correct model identity or runtime support.

- **Name binding.** Match `<module>.weight` exactly, or remove one initial `base_model.model.` prefix. If both keys exist, report ambiguity. A and B must have identical module names and optional slot suffixes. No partial layer-name guesses.
- **Rank rules.** Supply a positive integer `r` and optional `rank_pattern`. The supported suffix subset includes letters, digits, underscores, hyphens, single-character dots and escaped literal dots. A suffix must start at a module boundary. Conflicting overlapping rules produce a review even if one matches the observed rank. Unsupported syntax disables the rank check and generates a warning. Config-supplied regular expressions are never executed.
- **Targets.** A list of `target_modules` is checked against observed pair names at component boundaries. Missing configured suffixes and pairs outside the list are reported. A regex string or `all-linear` requires manual review. This does not infer which layers a trainer intended to adapt.
- **Extra weights.** Checks direct `lm_head`, `embed_tokens`, `word_embeddings` and `wte` weights plus named `modules_to_save` matrices. A row count difference can be a clue to resized embeddings. It does not establish which tokens were added.

These checks address reported [rank-pattern reload failures](https://github.com/huggingface/peft/issues/3737), [overlapping rank rules](https://github.com/huggingface/peft/issues/3818) and [size changes after adding tokens](https://github.com/huggingface/peft/issues/1457). Consult the [PEFT checkpoint format](https://huggingface.co/docs/peft/developer_guides/checkpoint) and [Safetensors specification](https://github.com/safetensors/safetensors#format) for the underlying conventions.

## JavaScript API

```js
import { readBlob, inspect } from 'lora-fit-map';

// Use File objects from a browser file picker in your own bundled app.
const adapter = await readBlob(adapterFile);
const shards = [];
for (const file of baseFiles) {
  shards.push({ name: file.name, ...await readBlob(file) });
}
const report = inspect(adapter, shards);
console.log(report.summary, report.warnings);
```

`readHeader(fileSize, read)` takes an async range reader returning a Uint8Array for `read(offset, length)`. Shard numbers in reports are 1-based input positions. `inputs.bytesRead` includes each 8-byte prefix plus the declared header lengths. It excludes the optional config.

## Limits

- Dense 2D weights in F16, BF16, F32 or F64. No transposed Conv1D, quantized layouts, fused projections, LoRA embedding factors, multimodal name conversion, MoE or DoRA validation. Some layouts cannot be identified by shape. Do not rely on a pass to establish training quality, tokenizer alignment or successful inference.
- Checks filename completeness for `name-00001-of-00002.safetensors` sets and rejects duplicate base keys. A single unnumbered file is treated as the supplied base. Multiple unnumbered files produce a warning. It does not resolve an index or prove that files came from the same revision.
- The header reader rejects invalid or unsupported dtypes, duplicate keys, inconsistent lengths, gaps and overlaps. This is a bounded shape inspection, not a full file validator. Header shapes and reported file size can be accurate even if weight values are corrupt.
- At most 16 MiB per header, 64 MiB combined header budget, 1 MiB config, 512 base files, 100,000 tensors per file, 250,000 base keys and 25,000 adapter groups. Prefer a stable local snapshot. Use the CLI when inspecting many shards.

## Development

```sh
node --test
node bundle.mjs
npm install
npx playwright install chromium firefox webkit
npm run browser
```

Set `FIT_ENGINE=firefox` or `FIT_ENGINE=webkit` to change the browser. For installed Chrome use `FIT_CHANNEL=chrome`. The optional `python interop.py` test uses NumPy and Safetensors to exchange tiny files with Node in both directions. No external checkpoints required. Edit `lab.html` and the source modules, then rebuild the self-contained `index.html`.

[MIT license](LICENSE)

## Related tools

- [Trace Token Check](https://github.com/abdallah-mosulhy/trace-token-check) — Find token totals counted in both a wrapper and its child calls.
- [Parquet Heads](https://github.com/abdallah-mosulhy/parquet-heads) — See which columns disappear when the first input file changes.
