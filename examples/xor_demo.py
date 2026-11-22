"""Run the XOR fixture using only the public AXL CLI; all model math lives in AXL."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


EXAMPLES = Path(__file__).resolve().parent
PARAMETERS = ("p.hidden.w", "p.hidden.b", "p.output.w", "p.output.b")


def cli(*args):
    process = subprocess.run(
        [sys.executable, "-m", "axl", *map(str, args)],
        cwd=EXAMPLES.parent, capture_output=True, text=True,
    )
    if process.returncode:
        raise SystemExit(process.stderr.strip())
    return json.loads(process.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=EXAMPLES / "xor.axl")
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    source = args.source.resolve()
    fixture = EXAMPLES / "xor.json"
    training = cli("train", source, "--inputs", fixture, "--entry", "loss",
                   "--trainable", *PARAMETERS, "--lr", "0.1", "--steps", args.steps)
    values = training["values"]
    layers = {layer: {field: values[f"p.{layer}.{field}"] for field in ("w", "b")}
              for layer in ("hidden", "output")}
    with tempfile.TemporaryDirectory() as directory:
        inputs = Path(directory) / "forward.json"
        inputs.write_text(json.dumps({"p": layers, "x": values["x"]}), encoding="utf-8")
        inference = cli("run", source, "--inputs", inputs, "--entry", "XorNet.forward")
    scores = [row[0] for row in inference["result"]]
    labels = [int(score >= 0.5) for score in scores]
    targets = [int(row[0]) for row in values["target"]]
    print(json.dumps({
        "environment": training["environment"], "hidden_width": len(layers["hidden"]["b"]),
        "steps": args.steps, "initial_loss": training["steps"][0]["loss"],
        "final_loss": training["steps"][-1]["after"], "inputs": values["x"],
        "scores": scores, "labels": labels, "correct": sum(a == b for a, b in zip(labels, targets)),
    }, indent=2))


if __name__ == "__main__":
    main()
