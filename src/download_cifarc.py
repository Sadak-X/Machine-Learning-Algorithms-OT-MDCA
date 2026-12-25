import os
import tarfile
import time
import urllib.request
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

CORRUPTIONS_15 = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]

URLS = {
    "CIFAR-10-C": "https://zenodo.org/api/records/2535967/files/CIFAR-10-C.tar/content",
    "CIFAR-100-C": "https://zenodo.org/api/records/3555552/files/CIFAR-100-C.tar/content",
}

def download_file(url: str, dest: str):
    if os.path.exists(dest) and os.path.getsize(dest) > 2_500_000_000:
        print(f"[Skip] Already downloaded {dest}", flush=True)
        return
    proxy_url = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    if proxy_url:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}))
    else:
        opener = urllib.request.build_opener()
    t0 = time.time()
    print(f"[Download] {url} -> {dest}", flush=True)
    with opener.open(url, timeout=60) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        last_log = t0
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            now = time.time()
            if now - last_log >= 15:
                mb = done / 1e6
                tot_mb = total / 1e6
                spd = mb / max(now - t0, 1e-3)
                print(f"  {os.path.basename(dest)}: {mb:.1f}/{tot_mb:.1f} MB ({spd:.2f} MB/s)", flush=True)
                last_log = now
    print(f"[Done] {dest} in {time.time()-t0:.1f}s", flush=True)

def extract_sev5(tar_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    print(f"[Extract Sev-5] {tar_path} -> {out_dir}", flush=True)
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            base = os.path.basename(member.name)
            if base == "labels.npy":
                f = tf.extractfile(member)
                arr = np.load(f)
                # Official CIFAR-C stores 50,000 labels (5x repeated 10,000)
                np.save(os.path.join(out_dir, "labels.npy"), arr[40000:50000].astype(np.int64))
            elif base.endswith(".npy") and base[:-4] in CORRUPTIONS_15:
                f = tf.extractfile(member)
                arr = np.load(f)
                # Severity 5 is indices [40000:50000]
                np.save(os.path.join(out_dir, base), arr[40000:50000])
                print(f"  extracted {base} shape={arr[40000:50000].shape}", flush=True)

if __name__ == "__main__":
    for name, url in URLS.items():
        out_dir = os.path.join(DATA_DIR, f"{name}-sev5")
        if os.path.exists(os.path.join(out_dir, "labels.npy")) and all(
            os.path.exists(os.path.join(out_dir, f"{c}.npy")) for c in CORRUPTIONS_15
        ):
            print(f"[Skip] {name} sev5 already extracted", flush=True)
            continue
        tar_path = os.path.join(DATA_DIR, f"{name}.tar")
        download_file(url, tar_path)
        extract_sev5(tar_path, out_dir)
        # Remove huge tar to save disk space
        try:
            os.remove(tar_path)
            print(f"[Cleanup] Removed {tar_path}", flush=True)
        except Exception as e:
            print(f"[Warn] Could not remove {tar_path}: {e}", flush=True)
    print("[CIFAR-C ALL DONE]", flush=True)
