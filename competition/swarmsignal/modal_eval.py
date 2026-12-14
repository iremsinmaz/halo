"""Score the base model and the trained adapter on the frozen eval with the local transformers backend, on Modal.

modal run competition/swarmsignal/modal_eval.py --episodes 10
"""

from pathlib import Path

import modal

HERE = Path(__file__).parent
BASE = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTER = "irems3223/swarmsignal-qwen3-4b-lora"

app = modal.App("swarmsignal-eval")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp", "PYTHONPATH": "/job"})
    .add_local_dir(
        str(HERE), "/job/swarmsignal", ignore=["**/__pycache__", "data/sft_train.jsonl", "data/train_episodes.jsonl"]
    )
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def score(model: str, episodes: int) -> str:
    import subprocess  # noqa: PLC0415 -- runs inside the Halo image only

    out = f"/mnt/halo/eval/{model.replace('/', '_')}"
    subprocess.run(
        [
            "python",
            "-m",
            "swarmsignal.evaluate",
            "--data",
            "/job/swarmsignal/data/eval.jsonl",
            "--arms",
            "pull,broadcast,lexical,oracle,model",
            "--hf-model",
            model,
            "--seed",
            "0",
            "--limit-episodes",
            str(episodes),
            "--out",
            out,
        ],
        cwd="/job",
        check=True,
    )
    volume.commit()
    return Path(out, "metrics.json").read_text()


@app.local_entrypoint()
def main(episodes: int = 10) -> None:
    for model, metrics in zip((BASE, ADAPTER), score.starmap([(BASE, episodes), (ADAPTER, episodes)])):
        print(f"===== {model}\n{metrics}")  # noqa: T201 -- Modal CLI output
