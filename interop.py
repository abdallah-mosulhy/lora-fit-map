"""Optional offline round trip with the Safetensors reference implementation."""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        adapter = root / "adapter_model.safetensors"
        base = root / "model.safetensors"
        weights = {
            "base_model.model.layer.q_proj.lora_A.weight": np.zeros((4, 32), np.float32),
            "base_model.model.layer.q_proj.lora_B.weight": np.zeros((16, 4), np.float32),
        }
        save_file(weights, str(adapter), metadata={"format": "pt"})
        save_file({"layer.q_proj.weight": np.zeros((16, 32), np.float16)}, str(base))
        report = subprocess.check_output(
            ["node", "cli.mjs", "--check", "--json", str(adapter), str(base)]
        )
        row = json.loads(report)["rows"][0]
        assert row["rank"] == 4 and row["implied"] == [16, 32]

        script = """
            import {writeFileSync} from 'node:fs';
            import {sample} from './sample.mjs';
            const files=sample(true);
            writeFileSync(process.argv[1],files.adapter);
            writeFileSync(process.argv[2],files.base);
        """
        subprocess.run(
            ["node", "--input-type=module", "-e", script, str(adapter), str(base)], check=True
        )
        assert len(load_file(str(adapter))) == 49
        assert len(load_file(str(base))) == 25
        print("Python to Node and Node to Python passed with tiny synthetic files.")


if __name__ == "__main__":
    main()
