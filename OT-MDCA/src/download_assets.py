import os
import sys
import time
import urllib.request

# Configure proxy if provided via environment
PROXY = os.environ.get("HTTP_PROXY") or os.environ.get("HTTPS_PROXY")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "cache", "hf")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

os.environ["HF_HOME"] = CACHE_DIR
os.environ["TORCH_HOME"] = os.path.join(BASE_DIR, "cache", "torch")

import torch
import torchvision
from transformers import CLIPModel, CLIPProcessor

def download_models():
    models = [
        "openai/clip-vit-base-patch16",
        "openai/clip-vit-base-patch32",
    ]
    for m in models:
        t0 = time.time()
        print(f"[Model] Downloading/verifying {m} ...", flush=True)
        CLIPProcessor.from_pretrained(m, cache_dir=CACHE_DIR)
        CLIPModel.from_pretrained(m, cache_dir=CACHE_DIR)
        print(f"[Model] Done {m} in {time.time() - t0:.1f}s", flush=True)

def download_torchvision_datasets():
    # 1. CIFAR-10 & CIFAR-100 test sets
    print("[Data] Downloading CIFAR-10 test ...", flush=True)
    torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True)
    print("[Data] Downloading CIFAR-100 test ...", flush=True)
    torchvision.datasets.CIFAR100(root=DATA_DIR, train=False, download=True)

    # 2. Cross-Domain datasets (standard TPT / TDA benchmarks)
    for name, fn in [
        ("EuroSAT", lambda: torchvision.datasets.EuroSAT(root=DATA_DIR, download=True)),
        ("Flowers102", lambda: torchvision.datasets.Flowers102(root=DATA_DIR, split="test", download=True)),
        ("DTD", lambda: torchvision.datasets.DTD(root=DATA_DIR, split="test", download=True)),
        ("OxfordIIITPet", lambda: torchvision.datasets.OxfordIIITPet(root=DATA_DIR, split="test", download=True)),
        ("Caltech101", lambda: torchvision.datasets.Caltech101(root=DATA_DIR, download=True)),
    ]:
        t0 = time.time()
        print(f"[Data] Downloading {name} ...", flush=True)
        try:
            ds = fn()
            print(f"[Data] Done {name}: {len(ds)} samples in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:
            print(f"[Data] WARNING: Failed {name}: {e}", flush=True)

if __name__ == "__main__":
    print("Proxy:", PROXY, flush=True)
    download_models()
    download_torchvision_datasets()
    print("[ALL DONE]", flush=True)
