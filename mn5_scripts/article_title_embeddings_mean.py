#!/usr/bin/env python3
"""Average F2LLM-v2-14B article-title embeddings for every topic path.

Run in a GPU allocation on MN5 (defaults to articles_file_13 through _22):
    python -u scripts/article_title_embeddings_mean.py
Auto uses every visible CUDA GPU on one node (respecting CUDA_VISIBLE_DEVICES).
Select GPUs explicitly, or keep a single GPU:
    python -u scripts/article_title_embeddings_mean.py --devices cuda:0 cuda:1
    python -u scripts/article_title_embeddings_mean.py --device cuda:0
Or supply local files, including extensionless TSV files:
    python -u scripts/article_title_embeddings_mean.py --articles 'data/raw/articles_file_*'

Requires numpy, torch, sentence-transformers, transformers, and huggingface_hub.
Multi-GPU encoding uses a persistent SentenceTransformer process pool with one
full model replica per GPU; each GPU must fit the model. The parent loads the
model into CPU shared memory and alone reads, deduplicates, aggregates, and writes.
For offline nodes, pre-cache codefuse-ai/F2LLM-v2-14B in a shared HF_HOME and
set HF_HUB_OFFLINE=1. As in topic_labels_embeddings.py, titles use an empty
prompt and unit-length embeddings. Exported means are NOT renormalized.
Each article contributes once to its full path and each nonempty ancestor.
Missing titles (empty or NA) are skipped. Repeated article IDs are counted
once; conflicting titles or topic paths for the same ID raise an error.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


MODEL_ID = "codefuse-ai/F2LLM-v2-14B"
TOPIC_COLUMNS = ["Topic_1", "Topic_2", "Topic_3"]
ARTICLE_DIR = Path("/gpfs/scratch/bsc100/max/derstandard_backup_medea/derstandard/release_version/articles_files")
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data/processed/article_title_embedding_means.csv"


def resolve_devices(requested_device, requested_devices, torch):
    if requested_devices is not None:
        targets = requested_devices
        if not targets:
            raise ValueError("--devices requires at least one CUDA device")
    elif requested_device == "auto":
        if torch.cuda.is_available():
            targets = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        else:
            targets = ["mps" if torch.backends.mps.is_available() else "cpu"]
    else:
        targets = [requested_device]

    devices = []
    for target in targets:
        device = torch.device(target)
        if requested_devices is not None and device.type != "cuda":
            raise ValueError("--devices accepts only CUDA devices, e.g. cuda:0 cuda:1")
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA was requested but is not available")
            index = torch.cuda.current_device() if device.index is None else device.index
            if index >= torch.cuda.device_count():
                raise ValueError(f"{target} is not visible; only {torch.cuda.device_count()} CUDA GPUs are visible")
            device = torch.device("cuda", index)
        devices.append(str(device))
    if len(set(devices)) != len(devices):
        raise ValueError("Each CUDA device may only be selected once")
    return devices


def embedding_dtype(devices, torch):
    if devices[0].startswith("cuda"):
        for device in devices:
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported():
                    return torch.float16
        return torch.bfloat16
    return torch.float16 if devices[0] == "mps" else torch.float32


def expand_inputs(patterns):
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(str(pattern)))
        if not matches:
            raise ValueError(f"No article files match: {pattern}")
        paths.extend(Path(p).resolve() for p in matches)
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate input paths would count data twice")
    if not all(p.is_file() for p in paths):
        raise ValueError("All article inputs must be files")
    return paths


def iter_articles(paths, stats):
    seen = {}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            # Literal quotes and backslashes in these TSV exports are text, not CSV quoting/escape syntax.
            reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
            header = next(reader, [])
            required = ["Article_Id", *TOPIC_COLUMNS, "Title"]
            if len(set(header)) != len(header) or not set(required).issubset(header):
                raise ValueError(f"Invalid article header: {path}")
            indices = [header.index(name) for name in required]
            for fields in reader:
                stats["rows"] += 1
                if len(fields) != len(header):
                    raise ValueError(f"Invalid article row: {path}:{reader.line_num}")
                article_id, *values = [fields[i] for i in indices]
                if not article_id.strip():
                    raise ValueError(f"Missing article ID: {path}:{reader.line_num}")
                topics = tuple("" if x.strip() in ("", "NA") else x.strip() for x in values[:3])
                title = values[3].strip()
                # Keep a small digest per article instead of retaining all titles.
                signature = hashlib.sha256(json.dumps([topics, title], ensure_ascii=False).encode()).digest()
                previous = seen.get(article_id)
                if previous is not None:
                    if previous != signature:
                        raise ValueError(f"Conflicting article ID {article_id!r}: {path}:{reader.line_num}")
                    stats["duplicates"] += 1
                    continue
                seen[article_id] = signature
                if title in ("", "NA"):
                    stats["missing_title"] += 1
                    continue
                if not any(topics):
                    stats["no_topic"] += 1
                    continue
                yield topics, title


def aggregate_titles(articles, model, batch_size, chunk_size, max_seq_length, devices=None):
    sums, counts = {}, {}
    chunk = []
    pool = None

    def consume():
        texts = [title for _, title in chunk]
        lengths = model.tokenizer(texts, truncation=False, padding=False, return_length=True)["length"]
        if max(lengths) > max_seq_length:
            raise ValueError("Increase --max-seq-length: at least one title would be truncated")
        parallel_kwargs = {}
        if pool is not None:
            # Split each bounded input chunk across workers, including the final partial chunk.
            parallel_kwargs = dict(pool=pool, chunk_size=(len(texts) + len(devices) - 1) // len(devices))
        vectors = np.asarray(model.encode(
            texts, batch_size=batch_size, prompt="", normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False, **parallel_kwargs), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunk) or vectors.shape[1] < 1:
            raise ValueError("Invalid title embedding shape")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError("Expected finite, nonzero title embeddings")
        vectors = vectors / norms  # Normalize in float32, as in topic_labels_embeddings.py.
        for (topics, _), vector in zip(chunk, vectors):
            for depth in range(1, 4):
                if not topics[depth - 1]:
                    continue
                key = topics[:depth] + ("",) * (3 - depth)
                if key not in sums:
                    sums[key] = np.zeros(vectors.shape[1], dtype=np.float64)
                    counts[key] = 0
                sums[key] += vector
                counts[key] += 1

    used = 0
    try:
        if devices and len(devices) > 1:
            print(f"Starting embedding workers on {', '.join(devices)}", flush=True)
            pool = model.start_multi_process_pool(target_devices=devices)
        for article in articles:
            chunk.append(article)
            used += 1
            if len(chunk) == chunk_size:
                consume()
                chunk.clear()
                print(f"Embedded {used:,} titles; {len(sums):,} topic paths", flush=True)
        if chunk:
            consume()
        if not sums:
            raise ValueError("No articles with a title and topic were found")
        return sums, counts, used
    finally:
        if pool is not None:
            model.stop_multi_process_pool(pool)


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            write(stream)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_means(output, sums, counts):
    dimensions = len(next(iter(sums.values())))

    def write(stream):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([*TOPIC_COLUMNS, "N_embeddings", *[f"dim_{i + 1}" for i in range(dimensions)]])
        for topic in sorted(sums):
            writer.writerow([*topic, counts[topic], *sums[topic] / counts[topic]])

    atomic_write(output, write)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--articles", nargs="+", help="Article TSV paths or quoted wildcard patterns (default: MN5 files 13–22)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--revision", default="main", help="Hugging Face model revision or commit")
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--device", default="auto",
                              help="Torch device: cuda:0, mps, cpu, or auto (default: all visible CUDA GPUs, else MPS/CPU)")
    device_group.add_argument("--devices", nargs="+", metavar="CUDA",
                              help="Explicit CUDA devices on this node, e.g. cuda:0 cuda:1")
    parser.add_argument("--batch-size", type=int, default=1, help="Encoding batch size per GPU worker (default: 1)")
    parser.add_argument("--chunk-size", type=int, default=256, help="Maximum number of titles buffered (default: 256)")
    parser.add_argument("--max-seq-length", type=int, default=512)
    args = parser.parse_args(argv)
    if min(args.batch_size, args.chunk_size, args.max_seq_length) < 1:
        parser.error("--batch-size, --chunk-size and --max-seq-length must be positive")
    paths = expand_inputs(args.articles or [ARTICLE_DIR / f"articles_file_{year}" for year in range(13, 23)])
    output = args.output.resolve()
    metadata_path = output.with_suffix(".json")
    if output == metadata_path or any(p in paths for p in (output, metadata_path)):
        parser.error("Output CSV and metadata JSON must be distinct from each other and the inputs")
    sources = [dict(path=str(p), bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in paths]

    import torch
    import sentence_transformers
    import transformers
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.constants import HF_HUB_OFFLINE
    from sentence_transformers import SentenceTransformer

    try:
        devices = resolve_devices(args.device, args.devices, torch)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    dtype = embedding_dtype(devices, torch)
    if HF_HUB_OFFLINE:
        snapshot = Path(snapshot_download(MODEL_ID, revision=args.revision, local_files_only=True))
        revision, model_source = snapshot.name, str(snapshot)
    else:
        revision = HfApi().model_info(MODEL_ID, revision=args.revision).sha
        model_source = MODEL_ID
    # The pool shares CPU weights with spawned workers, which each move their replica to a GPU.
    load_device = "cpu" if len(devices) > 1 else devices[0]
    print(f"Loading {MODEL_ID}@{revision} for {', '.join(devices)}, dtype={dtype}", flush=True)
    model = SentenceTransformer(model_source, revision=revision, device=load_device, model_kwargs={"torch_dtype": dtype})
    model.max_seq_length = args.max_seq_length
    stats = dict(rows=0, duplicates=0, missing_title=0, no_topic=0)
    sums, counts, used = aggregate_titles(iter_articles(paths, stats), model, args.batch_size,
                                         args.chunk_size, args.max_seq_length, devices=devices)
    metadata = dict(
        settings=dict(model_id=MODEL_ID, requested_revision=args.revision, sources=sources,
                      embedding_input="article_title", grouping="full_path_and_ancestors", prompt="",
                      normalize_embeddings=True, normalize_means=False, max_seq_length=args.max_seq_length),
        resolved_revision=revision, topics=len(sums), dimensions=len(next(iter(sums.values()))),
        articles_embedded=used, stats=stats, device=devices[0] if len(devices) == 1 else devices,
        dtype=str(dtype), batch_size_per_device=args.batch_size, chunk_size=args.chunk_size,
        versions=dict(torch=torch.__version__, transformers=transformers.__version__,
                      sentence_transformers=sentence_transformers.__version__))
    write_means(output, sums, counts)
    atomic_write(metadata_path, lambda stream: stream.write(json.dumps(metadata, indent=2) + "\n"))
    print(f"Saved {len(sums):,} paths from {used:,} titles to {output}; {stats}", flush=True)


if __name__ == "__main__":
    main()
