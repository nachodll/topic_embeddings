"""Temporal referencing of topic targets with shared author contexts."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import sgns
from .sgns import train_prepared, read_vectors, normalize_rows

MISSING = {'', 'na', 'nan', 'null', 'none'}


def build_trainer(output_dir, tool_dir=sgns.TOOL_DIR, commit=sgns.TOOL_COMMIT):
    """Prepare the shared SGNS executable through the temporal model's API."""
    return sgns.build_trainer(output_dir, tool_dir=tool_dir, commit=commit)


def prepare_corpus(root, output, years=tuple(range(2013, 2023)), chunk_size=250_000):
    """Build an unshuffled topic/year-author corpus from processed comments.
    Files written under output:
        ``pairs.bin``, ``coverage.csv``, ``user_mapping.csv`` and``data_audit.json``
    """
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'data_audit.json').unlink(missing_ok=True)

    # Load topics and articles
    topics = pd.read_csv(root/'data/processed/top_1000_topics.csv', dtype=str, keep_default_na=False)
    topics = topics[['Topic_Id', 'Topic_1', 'Topic_2', 'Topic_3']].copy()
    assert topics.Topic_Id.is_unique
    articles = pd.read_csv(root/'data/processed/top_1000_articles.csv', dtype=str, keep_default_na=False)
    comments_path = root/'data/processed/top_1000_comments.csv'
    assert articles.Article_Id.is_unique

    # Map each topic-year to a unique target code, target token and temporal token
    topic_codes = dict(zip(topics.Topic_Id, range(len(topics))))
    article_codes = articles.set_index('Article_Id').Topic_Id.map(topic_codes)
    assert article_codes.notna().all()
    year_codes = dict(zip(years, range(len(years))))
    mapping = topics.merge(pd.DataFrame({'Year': years}), how='cross')
    mapping['Target_Code'] = np.arange(len(mapping))
    mapping['Target_Token'] = 't' + mapping.Target_Code.astype(str)
    mapping['Temporal_Token'] = 'topic_' + mapping.Topic_Id + '@' + mapping.Year.astype(str)

    # For each comment, map the article to its topic and year, and the author to a unique code
    counts = np.zeros(len(mapping), dtype=np.int64)
    users, audit = {}, Counter()
    with (output/'pairs.bin').open('wb') as dest:
        for chunk in pd.read_csv(comments_path, usecols=[
                                     'Author_Id','Article_Id','Timestamp','Article_Month','Article_Year'],
                                 dtype=str, keep_default_na=False, chunksize=chunk_size):
            audit['input_rows'] += len(chunk)
            chunk = chunk.copy()
            codes = chunk.Article_Id.map(article_codes)
            chunk = chunk.loc[codes.notna()].copy()
            codes = codes.loc[chunk.index]
            valid_author = ~chunk.Author_Id.str.strip().str.lower().isin(MISSING)
            dates = pd.to_datetime(pd.to_numeric(chunk.Timestamp, errors='coerce'), unit='s', utc=True, errors='coerce')
            article_year = pd.to_numeric(chunk.Article_Year, errors='coerce')
            article_month = pd.to_numeric(chunk.Article_Month, errors='coerce')
            yc = article_year.map(year_codes)
            valid_period = yc.notna() & article_month.between(1, 12) & article_month.mod(1).eq(0)
            audit['missing_author_selected'] += int((~valid_author).sum())
            audit['invalid_or_out_of_range_article_period_selected'] += int((~valid_period).sum())
            audit['invalid_comment_timestamp_selected'] += int(dates.isna().sum())
            audit['comment_period_differs_from_article_period_selected'] += int((
                dates.notna() & valid_period
                & ((dates.dt.year != article_year) | (dates.dt.month != article_month))
            ).sum())
            good = valid_author & valid_period
            authors = chunk.loc[good, 'Author_Id'].str.strip()
            for author in authors.unique():
                if author not in users:
                    users[author] = len(users)
            targets = (codes.loc[good].to_numpy(dtype=np.int32)*len(years) + yc.loc[good].to_numpy(dtype=np.int32))
            contexts = authors.map(users).to_numpy(dtype=np.int32)
            np.column_stack([targets, contexts]).astype(np.int32).tofile(dest)
            counts += np.bincount(targets, minlength=len(mapping))
            audit['training_pairs'] += len(targets)
        print(f'{comments_path.name}: {audit["training_pairs"]:,} retained pairs', flush=True)
    if not audit['training_pairs'] or len(users) < 2:
        raise ValueError('Insufficient valid training data.')
    pairs = np.memmap(output/'pairs.bin', dtype=np.int32, mode='r', shape=(audit['training_pairs'], 2))
    # Unique target/author combinations, without Python sets for every target.
    packed = pairs[:, 0].astype(np.int64)*len(users) + pairs[:, 1]
    unique = np.unique(packed)
    mapping['Comments'] = counts
    mapping['Authors'] = np.bincount(unique // len(users), minlength=len(mapping))
    mapping.to_csv(output/'coverage.csv', index=False)
    pd.DataFrame({'Author_Id': list(users), 'User_Code': list(users.values())}).to_csv(output/'user_mapping.csv', index=False)
    audit['users'] = len(users)
    (output/'data_audit.json').write_text(json.dumps(dict(audit), indent=2)+'\n')
    return mapping, dict(audit)


def make_control(pairs, mapping, seed):
    """uthors are randomly reassigned to years within each topic, preserves
    topic/author counts but destroys author/year association.
    """
    result = np.array(pairs, copy=True)
    base = pd.factorize(mapping.Topic_Id, sort=False)[0][pairs[:, 0]]
    order = np.argsort(base, kind='stable')
    breaks = np.flatnonzero(np.diff(base[order])) + 1
    rng = np.random.default_rng(seed)
    for ix in np.split(order, breaks):
        result[ix, 1] = rng.permutation(result[ix, 1])
    return result


def fit(pairs, mapping, trainer, output, seed=42, dimensions=300, negative=5,
        alpha=0.025, sample=0.001, epochs=1, threads=1):
    """One pooled SGNS space: time-specific targets, timeless author contexts."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Copy so the source corpus/control is never modified by the training shuffle.
    shuffled = np.array(pairs, copy=True)
    np.random.default_rng(seed).shuffle(shuffled, axis=0)
    tc = np.bincount(shuffled[:,0], minlength=len(mapping))
    uc = np.bincount(shuffled[:,1])
    with (output/'pairs.txt').open('w') as f:
        f.write('\n')  # word2vecf skips the first line
        for start in range(0, len(shuffled), 250_000):
            f.writelines(map('{} {}\n'.format, ('t'+str(t) for t in shuffled[start:start+250_000,0]),
                            ('u'+str(u) for u in shuffled[start:start+250_000,1])))
    del shuffled
    # Reserve index zero: word2vecf excludes it from negative context sampling.
    for name, prefix, counts in [('topics.vocab','t',tc), ('users.vocab','u',uc)]:
        with (output/name).open('w') as f:
            f.write('</s> 0\n')
            f.writelines(f'{prefix}{i} {n}\n' for i,n in enumerate(counts) if n)
    train_prepared(trainer, output, output, dimensions=dimensions, negative=negative,
                   alpha=alpha, sample=sample, epochs=epochs, threads=threads, dump_context=False)
    present = tc > 0
    values = np.full((len(mapping), dimensions), np.nan, dtype=np.float32)
    values[present] = read_vectors(output/'topic_vectors.txt', mapping.loc[present,'Target_Token'])
    normalized = values.copy()
    normalized[present], zeros = normalize_rows(values[present])
    if len(zeros):
        raise ValueError('Zero target vectors')
    np.savez_compressed(output/'embeddings.npz', raw=values, normalized=normalized,
                        target_code=mapping.Target_Code.to_numpy())
    for name, array in [('raw',values), ('normalized',normalized)]:
        pd.concat([mapping.reset_index(drop=True),pd.DataFrame(array, columns=[f'embedding_{i:03d}' for i in range(dimensions)])],axis=1).to_csv(output/f'topic_year_embeddings_{name}.csv',index=False)
    for name in ['pairs.txt','topics.vocab','users.vocab']:
        (output/name).unlink()
    return normalized


def distances(mapping, vectors, min_comments=100, min_authors=20):
    """Adjacent calendar years only; baseline is first adequately supported year."""
    rows = []
    for topic, g in mapping.groupby('Topic_Id', sort=False):
        g = g.sort_values('Year')
        good = g[(g.Comments >= min_comments) & (g.Authors >= min_authors)]
        good = good[np.isfinite(vectors[good.Target_Code]).all(axis=1)]
        if good.empty:
            continue
        baseline = good.iloc[0]
        by_year = {int(r.Year): r for r in good.itertuples()}
        for r in good.itertuples():
            prev = by_year.get(r.Year-1)
            distance = lambda a,b: float(np.clip(1-np.dot(vectors[a],vectors[b]),0,2))
            rows.append(dict(Topic_Id=topic, Year=r.Year, Baseline_Year=int(baseline.Year),
                             Comments=r.Comments, Authors=r.Authors,
                             adjacent=distance(r.Target_Code,prev.Target_Code) if prev else np.nan,
                             baseline=distance(r.Target_Code,int(baseline.Target_Code))))
    return pd.DataFrame(rows)