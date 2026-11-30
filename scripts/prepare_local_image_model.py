"""Install the pinned TinySD model, converting tensor-only weights to safetensors.

Run with the optional local-images runtime. No remote Python code is loaded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

REPOSITORY = "segmind/tiny-sd"
REVISION = "cad0bd7495fa6c4bcca01b19a723dc91627fe84f"


def install(destination):
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError("Choose an empty model directory")
    with tempfile.TemporaryDirectory(prefix=".local-model-", dir=destination.parent) as working:
        root = Path(working)
        snapshot_download(REPOSITORY, revision=REVISION, local_dir=root,
            allow_patterns=["model_index.json", "README.md", "scheduler/*.json", "tokenizer/*",
                            "text_encoder/*.json", "text_encoder/*.bin", "unet/*.json", "unet/*.bin", "vae/*.json", "vae/*.bin"])
        fingerprints = {}
        for source in root.rglob("*.bin"):
            fingerprints[str(source.relative_to(root))] = hashlib.sha256(source.read_bytes()).hexdigest()
            weights = torch.load(source, map_location="cpu", weights_only=True)
            if not isinstance(weights, dict) or not all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in weights.items()):
                raise ValueError("The model did not contain a plain tensor dictionary")
            target = source.with_name("model.safetensors") if source.name == "pytorch_model.bin" else source.with_suffix(".safetensors")
            save_file({key: value.detach().contiguous() for key, value in weights.items()}, target, metadata={"format": "pt"})
            source.unlink()
        if not fingerprints:
            raise ValueError("No model weights were downloaded")
        shutil.rmtree(root / ".cache", ignore_errors=True)
        (root / "installation.json").write_text(json.dumps({"repository": REPOSITORY, "revision": REVISION,
            "license": "CreativeML-OpenRAIL-M", "original_sha256": fingerprints,
            "conversion": "torch.load(weights_only=True) to safetensors"}, indent=2))
        root.rename(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(install(args.destination))
