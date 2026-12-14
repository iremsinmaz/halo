"""Train the SwarmSignal router on Modal with Halo and publish the dataset and adapter on Hugging Face.

    modal run competition/swarmsignal/modal_train.py

Needs a Modal secret `huggingface-secret` holding HF_TOKEN with write access. Publishes, both public:
  dataset irems3223/swarmsignal-sft (the SFT rows) and model irems3223/swarmsignal-qwen3-4b-lora (the adapter).
"""

from pathlib import Path

import modal

HERE = Path(__file__).parent
DATASET_REPO = "irems3223/swarmsignal-sft"
MODEL_REPO = "irems3223/swarmsignal-qwen3-4b-lora"
CARD = (
    "This {kind} was made for the White Circle Halo Competition (track ft-hf), project SwarmSignal: routing "
    "team-board posts to agents under a token budget. Code and eval: "
    "https://github.com/iremsinmaz/halo/tree/work/competition/swarmsignal . Writeup: "
    "https://huggingface.co/spaces/irems3223/swarmsignal . {what}\n"
)

app = modal.App("swarmsignal-sft")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_file(str(HERE / "data" / "sft_train.jsonl"), "/job/sft_train.jsonl")
    .add_local_file(str(HERE / "configs" / "sft-qwen3-4b-lora.yaml"), "/job/sft.yaml")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def train() -> str:
    import os  # noqa: PLC0415 -- runs inside the Halo image only
    import subprocess  # noqa: PLC0415 -- runs inside the Halo image only

    from huggingface_hub import HfApi  # noqa: PLC0415 -- runs inside the Halo image only

    for sub in ("hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(DATASET_REPO, repo_type="dataset", private=False, exist_ok=True)
    api.upload_file(
        path_or_fileobj="/job/sft_train.jsonl", path_in_repo="train.jsonl", repo_id=DATASET_REPO, repo_type="dataset"
    )
    api.upload_file(
        path_or_fileobj=CARD.format(
            kind="dataset",
            what="Rows: router prompt and the counterfactual "
            "oracle's notify/inbox/drop decisions as JSON, from train episodes "
            "disjoint from the eval set.",
        ).encode(),
        path_in_repo="README.md",
        repo_id=DATASET_REPO,
        repo_type="dataset",
    )
    print("dataset published", flush=True)  # noqa: T201 -- Modal CLI output
    rc = subprocess.run(["python", "scripts/training/sft.py", "/job/sft.yaml"], cwd="/workspace").returncode
    if rc != 0:
        raise RuntimeError(f"sft.py exited {rc}")
    out = "/mnt/halo/checkpoints/swarmsignal-qwen3-4b-lora-v2"
    volume.commit()
    api.create_repo(MODEL_REPO, private=False, exist_ok=True)
    last = max(Path(out).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not (last / "adapter_config.json").exists():
        raise RuntimeError(f"no adapter in {last}: {sorted(x.name for x in last.iterdir())}")
    api.upload_folder(
        folder_path=str(last),
        repo_id=MODEL_REPO,
        ignore_patterns=["*.pt", "optimizer*", "scheduler*", "rng_state*", "trainer_state.json"],
    )
    api.upload_file(
        path_or_fileobj=CARD.format(
            kind="LoRA adapter for Qwen/Qwen3-4B-Instruct-2507",
            what=(
                f"Trained with Halo (examples-based config competition/swarmsignal/configs/sft-qwen3-4b-lora.yaml) on "
                f"https://huggingface.co/datasets/{DATASET_REPO} ."
            ),
        ).encode(),
        path_in_repo="README.md",
        repo_id=MODEL_REPO,
    )
    return f"https://huggingface.co/{MODEL_REPO}"


@app.local_entrypoint()
def main() -> None:
    print(train.remote())  # noqa: T201 -- Modal CLI output
