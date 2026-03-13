from huggingface_hub import hf_hub_download
from pathlib import Path

def ensure_segface():

    path = Path("../weights/SegFace/swinb_celeba_512/model_299.pt")

    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)

    print("Downloading SegFace model...")

    return hf_hub_download(
        repo_id="kartiknarayan/SegFace",
        filename="swinb_celeba_512/model_299.pt",
        local_dir="../weights/SegFace"
    )