"""Build the standalone Milltron-0.5B-V2 GitHub Release assets.

Run in an environment with torch, transformers, peft and accelerate installed.
The script downloads the public Qwen base (or uses --base), applies the
checked-in LoRA adapter, merges it, and packages:

  Milltron-0.5B-V2-deploy.zip
  Milltron-0.5B-V2.safetensors
  Milltron-0.5B-V2-LoRA.zip
  SHA256SUMS.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "Milltron-0.5B-V2"
BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_base(base: str) -> Path:
    local = Path(base)
    if local.exists():
        return local
    from huggingface_hub import snapshot_download

    allow = [
        "config.json",
        "generation_config.json",
        "merges.txt",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "chat_template.jinja",
        "LICENSE",
    ]
    errors = []
    for endpoint in (None, "https://hf-mirror.com"):
        try:
            kwargs = {}
            if endpoint:
                kwargs["endpoint"] = endpoint
            result = snapshot_download(
                base,
                cache_dir=str(ROOT / ".cache" / "hf"),
                allow_patterns=allow,
                **kwargs,
            )
            print(f"[base] downloaded from {endpoint or 'default endpoint'}: {result}", flush=True)
            return Path(result)
        except Exception as exc:  # noqa: BLE001 - retry through the mirror
            errors.append(f"{endpoint or 'default'}: {type(exc).__name__}: {exc}")
    raise RuntimeError("could not download base model:\n" + "\n".join(errors))


def merge_adapter(base_dir: Path, adapter_dir: Path, model_dir: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(base_dir))
    base = AutoModelForCausalLM.from_pretrained(
        str(base_dir), dtype=torch.float16, low_cpu_mem_usage=True
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    merged = model.merge_and_unload()
    model_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(model_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_dir)
    card = model_dir / "README.md"
    card.write_text(
        "# Milltron-0.5B-V2\n\n"
        "A 494M-parameter English conversation model initialized from "
        "Qwen2.5-0.5B-Instruct (Apache-2.0) and LoRA fine-tuned as "
        "Milltron-0.5B-V2.\n",
        encoding="utf-8",
    )
    print(
        f"[merge] wrote {model_dir} ({sum(p.numel() for p in merged.parameters()):,} parameters)",
        flush=True,
    )


def _ignore(directory, names):  # noqa: ARG001
    return {
        name
        for name in names
        if name in {"__pycache__", ".DS_Store", ".pytest_cache"} or name.endswith(".pyc")
    }


def _copy_selected_tree(stage: Path) -> None:
    shutil.copytree(ROOT / "chatlm", stage / "chatlm", ignore=_ignore)
    shutil.copytree(ROOT / "finetune", stage / "finetune", ignore=_ignore)
    shutil.copytree(ROOT / "configs", stage / "configs", ignore=_ignore)

    (stage / "data").mkdir(exist_ok=True)
    for name in ("eval_cases.jsonl", "eval_cases_v2.jsonl", "eval_memory.jsonl", "eval_coherence.jsonl"):
        shutil.copy2(ROOT / "data" / name, stage / "data" / name)
    (stage / "reports").mkdir(exist_ok=True)
    for report in sorted((ROOT / "reports").glob("*.json")):
        shutil.copy2(report, stage / "reports" / report.name)

    for relative in (
        "LICENSE",
        "requirements.txt",
        "pyproject.toml",
        "RELEASE_NOTES_Milltron-0.5B-V2.md",
    ):
        shutil.copy2(ROOT / relative, stage / relative)

    # The deploy zip is focused on Milltron-0.5B-V2, while the repository
    # README (covering both models) remains available as README-full.md.
    shutil.copy2(ROOT / "README.md", stage / "README-full.md")
    shutil.copy2(ROOT / "finetune" / "README.md", stage / "README.md")


def _write_checksums(out: Path, files: list[Path]) -> Path:
    lines = [f"{_sha256(path)}  {path.name}" for path in files]
    checksum_path = out / "SHA256SUMS.txt"
    checksum_path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return checksum_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE_MODEL_ID)
    parser.add_argument("--adapter", default="finetune/adapters/Milltron-0.5B-V2")
    parser.add_argument("--out", default="dist")
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    adapter_dir = Path(args.adapter).resolve()
    base_dir = resolve_base(args.base)

    with tempfile.TemporaryDirectory(prefix="milltron-v2-release-") as tmp:
        temp = Path(tmp)
        model_dir = temp / "model"
        merge_adapter(base_dir, adapter_dir, model_dir)

        stage = temp / MODEL_NAME
        _copy_selected_tree(stage)
        (stage / "checkpoints" / MODEL_NAME).parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(model_dir, stage / "checkpoints" / MODEL_NAME)
        # Also keep the base license with the redistributed model.
        license_src = base_dir / "LICENSE"
        if license_src.exists():
            shutil.copy2(license_src, stage / "checkpoints" / MODEL_NAME / "Qwen2.5-LICENSE.txt")

        deploy_zip = out / f"{MODEL_NAME}-deploy.zip"
        print(f"[zip] writing {deploy_zip}", flush=True)
        with zipfile.ZipFile(deploy_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    archive.write(path, f"{MODEL_NAME}/{path.relative_to(stage).as_posix()}")

        standalone = out / f"{MODEL_NAME}.safetensors"
        shutil.copy2(model_dir / "model.safetensors", standalone)

        lora_zip = out / f"{MODEL_NAME}-LoRA.zip"
        with zipfile.ZipFile(lora_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                archive.write(adapter_dir / name, f"{MODEL_NAME}-LoRA/{name}")
            archive.writestr(
                f"{MODEL_NAME}-LoRA/README.txt",
                "LoRA adapter for Milltron-0.5B-V2.\n"
                "Base model: Qwen/Qwen2.5-0.5B-Instruct\n"
                "Use with PeftModel.from_pretrained or finetune/qwen_chat.py --adapter.\n",
            )

    files = [deploy_zip, standalone, lora_zip]
    checksum = _write_checksums(out, files)
    manifest = {
        "model": MODEL_NAME,
        "base_model": BASE_MODEL_ID,
        "parameter_count": 494032768,
        "assets": [
            {"name": p.name, "size": p.stat().st_size, "sha256": _sha256(p)} for p in files
        ],
        "checksum_file": checksum.name,
    }
    (out / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
