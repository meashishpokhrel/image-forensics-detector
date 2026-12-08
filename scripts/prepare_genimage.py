"""Stream a GenImage subset from the Hugging Face mirror `nebula/GenImage-arrow`
and store it as small 256x256 JPEG files.

The full GenImage benchmark is ~2.6M images (several hundred GB), which does not
fit on a laptop. We therefore stream the Arrow shards over HTTP, keep only the
number of images we need, and throw the raw bytes away right after processing.

Preprocessing (identical for real and fake images, to avoid the JPEG/PNG format
shortcut described by Grommelt et al.):
    1. convert to RGB
    2. resize so that the shorter side is 256 px (bicubic, antialiased)
    3. center crop 256 x 256
    4. re-encode as JPEG, quality 95

Layout written to data/genimage/:
    train/{real,fake}/*.jpg               SD v1.4 training subset
    val/{real,fake}/*.jpg                 SD v1.4 held-out validation subset
    test/<generator>/{real,fake}/*.jpg    official test split, every generator
and data/edit_sources/*.jpg             real ImageNet photos (ADM *train* split,
                                        never used for detection) for the edit set.

Notes on the mirror: training shards are shuffled, so reading them in order
gives a random sample. Test shards are sorted (all real images first, then the
fake ones ordered by ImageNet class), so for the test split we read an equal
number of images from every shard that holds a given class.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import EDIT_SRC_DIR, GENERATORS, GENIMAGE_DIR, RAW, SEED  # noqa: E402

REPO = "https://huggingface.co/datasets/nebula/GenImage-arrow/resolve/main/"
SIZE = 256
LOCK = threading.Lock()


def get_manifest():
    path = RAW / "genimage_manifest.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(REPO + "manifest.json", timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    return json.loads(path.read_text())


def preprocess(img_bytes: bytes) -> bytes | None:
    """Resize shorter side to 256, center crop, JPEG q95."""
    try:
        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        return None
    w, h = im.size
    s = SIZE / min(w, h)
    im = im.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - SIZE) // 2, (h - SIZE) // 2
    im = im.crop((left, top, left + SIZE, top + SIZE))
    out = io.BytesIO()
    im.save(out, format="JPEG", quality=95)
    return out.getvalue()


def label_of(row: dict) -> str:
    return "real" if int(row["label"]) == 0 else "fake"


def stream_rows(shard_path: str):
    """Yield python-dict rows from one remote Arrow IPC stream shard.
    Leaving the generator early closes the HTTP connection, so only the bytes
    actually read are downloaded."""
    with requests.get(REPO + shard_path, stream=True, timeout=120) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        reader = pa.ipc.open_stream(r.raw)
        for batch in reader:
            for row in batch.to_pylist():
                yield row


def _load_seen(out_dir: Path, prefix: str):
    """Source paths already converted by an earlier (interrupted) run.
    JPEGs that were written but never logged are removed so they are redone."""
    seen, listed = set(), set()
    tsv = out_dir / "_sources.tsv"
    if tsv.exists():
        for line in tsv.read_text().splitlines():
            name, src = line.split("\t")
            if name.startswith(prefix + "_") and (out_dir / name).exists():
                seen.add(src)
                listed.add(name)
    for f in out_dir.glob(f"{prefix}_*.jpg"):
        if f.name not in listed:
            f.unlink()
    return seen


def read_classes(shards, quotas: dict, out_dirs: dict, pool, prefix, per_shard_cap=None, flush_every=48):
    """Collect quotas[c] images of every class c in `quotas` from `shards` (in order).
    Resumable: rows converted by an earlier run are skipped (but still count
    towards the per-shard cap, so the sample stays spread over the shards)."""
    counts, seen = {}, set()
    for c, d in out_dirs.items():
        d.mkdir(parents=True, exist_ok=True)
        s = _load_seen(d, prefix)
        seen |= s
        counts[c] = len(list(d.glob(f"{prefix}_*.jpg")))
    done = lambda: all(counts[c] >= quotas[c] for c in quotas)  # noqa: E731

    def flush(futs):
        meta = {c: [] for c in quotas}
        for fut, path, src, c in futs:
            data = fut.result()
            if data is not None:
                path.write_bytes(data)
                meta[c].append(f"{path.name}\t{src}\n")
        with LOCK:
            for c, lines in meta.items():
                with open(out_dirs[c] / "_sources.tsv", "a") as f:
                    f.writelines(lines)

    for shard in shards:
        if done():
            break
        taken = {c: 0 for c in quotas}
        futs = []
        for row in stream_rows(shard["path"]):
            c = label_of(row)
            if c not in quotas or counts[c] >= quotas[c]:
                if done():
                    break
                continue
            if per_shard_cap and taken[c] >= per_shard_cap:
                if all(taken[k] >= per_shard_cap or counts[k] >= quotas[k] for k in quotas):
                    break
                continue
            taken[c] += 1
            if row["image_path"] in seen:
                continue
            futs.append((pool.submit(preprocess, row["image"]),
                         out_dirs[c] / f"{prefix}_{c}_{counts[c]:05d}.jpg", row["image_path"], c))
            counts[c] += 1
            if len(futs) >= flush_every:
                flush(futs)
                futs = []
            if done():
                break
        flush(futs)
        with LOCK:
            print(f"  {prefix}: {counts} / {quotas}  ({shard['path'].split('/')[-1]})", flush=True)
    return counts


def test_jobs(m, per_class):
    jobs = []
    for gen in GENERATORS:
        b = m["bundles"]["test"][gen]
        n_real = b["counts"]["real"]
        real_sh, fake_sh, start = [], [], 0
        for s in b["shards"]:
            end = start + s["rows"]
            if start < n_real:
                real_sh.append(s)
            if end > n_real:
                fake_sh.append(s)
            start = end
        for cls, sh in (("real", real_sh), ("fake", fake_sh)):
            cap = math.ceil(per_class / len(sh))
            jobs.append((sh, {cls: per_class}, {cls: GENIMAGE_DIR / "test" / gen / cls}, gen, cap))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-class", type=int, default=10000)
    ap.add_argument("--val-per-class", type=int, default=1000)
    ap.add_argument("--test-per-class", type=int, default=1000)
    ap.add_argument("--edit-sources", type=int, default=2000)
    ap.add_argument("--only", default="all", help="all | train | test | edit")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--streams", type=int, default=4)
    args = ap.parse_args()

    m = get_manifest()
    jobs = []
    if args.only in ("all", "test"):
        jobs += test_jobs(m, args.test_per_class)
    if args.only in ("all", "edit"):
        jobs.append((m["bundles"]["train"]["ADM"]["shards"], {"real": args.edit_sources}, {"real": EDIT_SRC_DIR}, "src", None))
    pool_dir = GENIMAGE_DIR / "_sd14_pool"
    n = args.train_per_class + args.val_per_class
    if args.only in ("all", "train"):
        sd = m["bundles"]["train"]["stable_diffusion_v_1_4"]["shards"]
        # shards are shuffled: read two disjoint halves in parallel, both classes from each
        dirs = {c: pool_dir / c for c in ("real", "fake")}
        half = {"real": math.ceil(n / 2), "fake": math.ceil(n / 2)}
        jobs.append((sd[0::2], half, dirs, "sd14a", None))
        jobs.append((sd[1::2], half, dirs, "sd14b", None))

    jobs.sort(key=lambda j: 0 if j[3].startswith("sd14") else 1)  # longest jobs first
    with ProcessPoolExecutor(args.workers) as pool, ThreadPoolExecutor(args.streams) as tp:
        futs = [tp.submit(read_classes, sh, q, out, pool, pre, cap) for sh, q, out, pre, cap in jobs]
        for f in futs:
            f.result()

    if args.only in ("all", "train") and pool_dir.exists():
        for cls in ("real", "fake"):
            files = sorted((pool_dir / cls).glob("*.jpg"))
            random.Random(SEED).shuffle(files)
            for i, f in enumerate(files):
                split = "val" if i < args.val_per_class else "train"
                dst = GENIMAGE_DIR / split / cls
                dst.mkdir(parents=True, exist_ok=True)
                f.rename(dst / f.name)
    for split in ("train", "val"):
        for cls in ("real", "fake"):
            d = GENIMAGE_DIR / split / cls
            if d.exists():
                print(split, cls, len(list(d.glob("*.jpg"))))


if __name__ == "__main__":
    main()
