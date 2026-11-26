"""Chunked, cached user/topic/year counts for the static SGNS explorer."""

from hashlib import sha256
from pathlib import Path
import json
import os
import tempfile
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from scipy import sparse

from .sgns import normalize_author_ids


CACHE_VERSION = 1
YEAR_STRIDE = 10_000  # Zero is reserved for an unknown year.


def source_records(paths, root):
    """Describe sources without reading their contents; preserve the given order."""
    root = Path(root).resolve()
    records = []
    for source in paths:
        path = Path(source).resolve()
        stat = path.stat()
        try:
            name = str(path.relative_to(root))
        except ValueError:
            name = str(path)
        records.append({"path": name, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    return records


def _ordered_hash(values):
    encoded = json.dumps(list(values), ensure_ascii=False, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def _array_hash(values):
    return sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def _validate_counts(counts, years, audit, n_users, n_topics):
    if not sparse.isspmatrix_csr(counts):
        raise ValueError("User activity cache must be a CSR matrix.")
    if (not years or len(set(years)) != len(years)
            or any(year != "Unknown" and (not isinstance(year, int) or not 1 <= year < YEAR_STRIDE)
                   for year in years)):
        raise ValueError("Invalid user activity year domain.")
    if counts.shape != (n_users, n_topics * len(years)):
        raise ValueError("User activity dimensions do not match users, topics, and years.")
    counts.check_format(full_check=True)
    if (not np.issubdtype(counts.dtype, np.integer)
            or not np.isfinite(counts.data).all() or (counts.data <= 0).any()):
        raise ValueError("User activity counts must contain positive finite integers.")
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.int64)
    if (totals < 0).any() or int(totals.sum()) != int(audit["retained_comments"]):
        raise ValueError("User activity count totals disagree with the scan audit.")
    if int(np.count_nonzero(totals)) != int(audit["users_with_comments"]):
        raise ValueError("User activity user coverage disagrees with the scan audit.")
    if _array_hash(totals) != audit["user_totals_sha256"]:
        raise ValueError("User activity row totals disagree with the scan audit.")


def _write_cache(matrix_path, manifest_path, counts, manifest):
    """Replace the data first and its identifying manifest last."""
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_paths = []
    try:
        with tempfile.NamedTemporaryFile(dir=matrix_path.parent, suffix=".npz", delete=False) as handle:
            temporary_matrix = Path(handle.name)
        temporary_paths.append(temporary_matrix)
        sparse.save_npz(temporary_matrix, counts)
        with tempfile.NamedTemporaryFile(dir=manifest_path.parent, suffix=".json", mode="w",
                                         encoding="utf-8", delete=False) as handle:
            temporary_manifest = Path(handle.name)
            temporary_paths.append(temporary_manifest)
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
        os.replace(temporary_matrix, matrix_path)
        os.replace(temporary_manifest, manifest_path)
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)


def build_user_activity(comments_path, articles_path, topics_df, authors, cache_dir, root,
                        chunk_size=500_000, year_basis="comment", force=False):
    """Return ``(counts, years, audit)`` in the supplied user and topic order.

    The CSR columns use ``topic_index * len(years) + year_index``. Counts cover
    the selected article topics and supplied users. By default the year comes
    from the comment's Unix timestamp in UTC, including years outside the
    article corpus range. Invalid timestamps remain counted under ``Unknown``.
    Set ``year_basis='article'`` to use the processed ``Article_Year`` field.
    """
    if year_basis not in {"comment", "article"}:
        raise ValueError("year_basis must be 'comment' or 'article'.")
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")

    normalized_authors = normalize_author_ids(pd.Series(list(authors), dtype="string"))
    if normalized_authors.isna().any() or normalized_authors.duplicated().any():
        raise ValueError("Input author IDs must be valid and unique after normalization.")
    authors = normalized_authors.tolist()
    topic_ids = topics_df["Topic_Id"].astype("string").str.strip()
    if topic_ids.isna().any() or topic_ids.eq("").any() or topic_ids.duplicated().any():
        raise ValueError("Input Topic_Id values must be nonempty and unique.")
    topic_ids = topic_ids.tolist()
    if not authors or not topic_ids:
        raise ValueError("At least one author and one topic are required.")

    comments_path, articles_path = Path(comments_path), Path(articles_path)
    cache_dir = Path(cache_dir)
    matrix_path = cache_dir / f"user_topic_{year_basis}_year_counts.npz"
    manifest_path = cache_dir / f"user_topic_{year_basis}_year_manifest.json"
    signature = {
        "version": CACHE_VERSION,
        "year_basis": year_basis,
        "comment_timezone": "UTC",
        "sources": source_records([comments_path, articles_path, Path(__file__),
                                   Path(__file__).with_name("sgns.py")], root),
        "authors_sha256": _ordered_hash(authors),
        "topics_sha256": _ordered_hash(topic_ids),
        "n_users": len(authors),
        "n_topics": len(topic_ids),
    }
    if not force and matrix_path.exists() and manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
            if manifest["signature"] == signature:
                counts = sparse.load_npz(matrix_path).tocsr()
                years, audit = manifest["years"], manifest["audit"]
                _validate_counts(counts, years, audit, len(authors), len(topic_ids))
                print(f"Loaded cached activity: {counts.shape[0]:,} users, "
                      f"{audit['retained_comments']:,} comments.", flush=True)
                return counts, years, audit
        except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile):
            print("Activity cache failed validation; rebuilding it.", flush=True)

    articles = pd.read_csv(articles_path, usecols=["Article_Id", "Topic_Id"],
                           dtype="string", keep_default_na=False)
    articles["Article_Id"] = articles["Article_Id"].str.strip()
    articles["Topic_Id"] = articles["Topic_Id"].str.strip()
    if articles["Article_Id"].eq("").any():
        raise ValueError("Article mapping contains an empty Article_Id.")
    contradictory = articles.groupby("Article_Id", sort=False)["Topic_Id"].nunique().gt(1)
    if contradictory.any():
        raise ValueError("Article mapping assigns multiple topics to the same Article_Id.")
    articles = articles.drop_duplicates("Article_Id").set_index("Article_Id")
    topic_lookup = dict(zip(topic_ids, range(len(topic_ids))))
    article_to_topic = articles["Topic_Id"].map(topic_lookup)
    author_index = pd.Index(authors)
    del articles

    counts = sparse.csr_matrix((len(authors), len(topic_ids) * YEAR_STRIDE), dtype=np.int64)
    year_codes = set()
    audit = {
        "raw_rows": 0,
        "missing_author_rows": 0,
        "unmatched_user_rows": 0,
        "unmatched_topic_rows": 0,
        "invalid_year_rows_retained": 0,
        "retained_comments": 0,
        "year_basis": year_basis,
        "comment_timezone": "UTC",
        "scope": "Selected topics and supplied users in the current processed comments file",
        "exclusion_note": "Unmatched topic and author counts are independent and can overlap",
    }
    year_column = "Timestamp" if year_basis == "comment" else "Article_Year"
    chunks = pd.read_csv(comments_path, usecols=["Author_Id", "Article_Id", year_column],
                         dtype="string", keep_default_na=False, chunksize=chunk_size)
    for chunk_number, chunk in enumerate(chunks, start=1):
        audit["raw_rows"] += len(chunk)
        normalized = normalize_author_ids(chunk["Author_Id"])
        user_codes = author_index.get_indexer(normalized.fillna(""))
        topic_codes = chunk["Article_Id"].str.strip().map(article_to_topic)
        missing_author = normalized.isna().to_numpy()
        audit["missing_author_rows"] += int(missing_author.sum())
        audit["unmatched_user_rows"] += int(((user_codes < 0) & ~missing_author).sum())
        audit["unmatched_topic_rows"] += int(topic_codes.isna().sum())
        retain = (user_codes >= 0) & topic_codes.notna().to_numpy()
        if retain.any():
            raw_year = pd.to_numeric(chunk.loc[retain, year_column], errors="coerce")
            if year_basis == "comment":
                # pandas' float conversion can overflow before errors='coerce'
                # runs, so bound Unix seconds to the supported datetime range.
                bounded = raw_year.where(raw_year.between(-9_223_372_036, 9_223_372_036))
                dates = pd.to_datetime(bounded, unit="s", utc=True, errors="coerce")
                codes = dates.dt.year.fillna(0).to_numpy(dtype=np.int32)
            else:
                valid_year = raw_year.between(1, YEAR_STRIDE - 1) & raw_year.mod(1).eq(0)
                codes = raw_year.where(valid_year, 0).fillna(0).to_numpy(dtype=np.int32)
            year_codes.update(np.unique(codes).tolist())
            audit["invalid_year_rows_retained"] += int((codes == 0).sum())
            audit["retained_comments"] += int(retain.sum())
            columns = (topic_codes.loc[retain].to_numpy(dtype=np.int64) * YEAR_STRIDE + codes)
            addition = sparse.coo_matrix(
                (np.ones(len(columns), dtype=np.int64), (user_codes[retain], columns)),
                shape=counts.shape,
            ).tocsr()
            counts += addition
        if chunk_number % 10 == 0:
            print(f"Activity scan: {audit['raw_rows']:,} rows; "
                  f"{audit['retained_comments']:,} retained comments.", flush=True)

    # Compact the sparse temporary year space without materializing a dense array.
    ordered_codes = sorted(year_codes - {0}) + ([0] if 0 in year_codes else [])
    if not ordered_codes:
        ordered_codes = [0]
    years = [int(year) if year else "Unknown" for year in ordered_codes]
    selected_columns = (np.arange(len(topic_ids), dtype=np.int64)[:, None] * YEAR_STRIDE
                        + np.asarray(ordered_codes)[None, :]).ravel()
    counts = counts[:, selected_columns].tocsr()
    counts.sum_duplicates()
    counts.eliminate_zeros()
    counts.sort_indices()
    user_totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.int64)
    audit["users_with_comments"] = int(np.count_nonzero(user_totals))
    audit["users_without_comments"] = int(len(authors) - np.count_nonzero(user_totals))
    audit["user_totals_sha256"] = _array_hash(user_totals)
    audit["years"] = years
    audit["nonzero_user_topic_year_cells"] = int(counts.nnz)
    _validate_counts(counts, years, audit, len(authors), len(topic_ids))
    _write_cache(matrix_path, manifest_path, counts,
                 {"signature": signature, "years": years, "audit": audit})
    print(f"Activity complete: {audit['retained_comments']:,} comments, "
          f"{audit['users_with_comments']:,} users, years {years}.", flush=True)
    return counts, years, audit
