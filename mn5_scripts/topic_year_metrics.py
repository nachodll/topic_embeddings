#!/usr/bin/env python3
"""Compute publication-year community metrics on MN5 using disk-backed DuckDB.

Requires Python >=3.10 and DuckDB >=1.4,<2 (no pandas/GPU needed):
    python3 -m pip install 'duckdb>=1.4,<2'
    python3 -u scripts/topic_year_metrics.py --threads 16 --memory-limit 48GB

Defaults use the MN5 locations supplied for this project. See --help and
scripts/topic_year_metrics.md for definitions, outputs, and a Slurm example.
Years come from filenames, never from comment/vote timestamps. Votes require
a Comment_Id lookup to identify their topic. Exact article paths are counted
once; ancestors are not added. Only curated taxonomy_relocation edges merge.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time


RAW_DIR = Path('/gpfs/scratch/bsc100/nacho/raw')
TITLES_DIR = Path('/gpfs/scratch/bsc100/max/derstandard_backup_medea/derstandard/release_version/articles_files')
RELOCATIONS = Path('/home/bsc/bsc470474/data/topic_related_candidates.csv')
OUTPUT_DIR = Path('/gpfs/scratch/bsc100/nacho/topic_year_metrics')
TOPIC_COLUMNS = ('Topic_1', 'Topic_2', 'Topic_3')
MISSING = ('', 'na', 'n/a', 'nan', 'null', 'none', '<na>', 'nat', '\\n',
           '#na', '#n/a', '#n/a n/a', '-nan', '-1.#ind', '-1.#qnan', '1.#ind', '1.#qnan')
OUTPUTS = ('topic_year_metrics.csv', 'topic_year_metrics.parquet',
           'top_articles.csv', 'topic_aliases.csv', 'audit.json')
LOG = logging.getLogger('topic_year_metrics')


def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"


def sql_name(value):
    return '"' + str(value).replace('"', '""') + '"'


def valid_id(expression):
    markers = ', '.join(map(sql_string, MISSING))
    return f"({expression} IS NOT NULL AND lower(trim({expression})) NOT IN ({markers}))"


def normalize_topic(value):
    value = (value or '').strip()
    return '' if value.lower() in MISSING else value


def topic_path(parts):
    return '/'.join(p for p in parts if p)


def decode_path(value):
    parts = value.split('/')
    if not 1 <= len(parts) <= 3:
        raise ValueError(f'Invalid relocation topic path: {value!r}')
    parts += [''] * (3 - len(parts))
    return tuple(normalize_topic(p) for p in parts)


def input_year(token):
    return 2000 + int(token) if len(token) == 2 else int(token)


def discover(directory, kind, titles=False):
    """Accept YY/YYYY, one/two-digit months, and extensionless title files."""
    suffix = r'(?:\.tsv)?' if titles else r'\.tsv'
    middle = r'(?P<month>\d{1,2})_' if kind in ('comments', 'votes') else ''
    pattern = re.compile(rf'{kind}_file_{middle}(?P<year>\d{{2}}|\d{{4}}){suffix}')
    files = {}
    if not directory.is_dir():
        raise FileNotFoundError(f'Input directory does not exist: {directory}')
    for path in sorted(directory.iterdir()):
        match = pattern.fullmatch(path.name)
        if not match or not path.is_file():
            continue
        year = input_year(match['year'])
        month = int(match['month']) if 'month' in match.groupdict() else 0
        if month and not 1 <= month <= 12:
            raise ValueError(f'Invalid month in {path}')
        key = (year, month)
        if key in files:
            raise ValueError(f'Two {kind} files identify {key}: {files[key]}, {path}')
        files[key] = path.absolute()
    return files


def header(path, required):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        names = next(csv.reader(stream, delimiter='\t', quoting=csv.QUOTE_NONE), [])
    if len(names) != len(set(names)) or not set(required).issubset(names):
        raise ValueError(f'{path}: expected columns {list(required)}, got {names}')
    return names


def csv_source(paths):
    # Quotes and backslashes in the raw TSVs are literal text. IDs stay strings.
    values = ', '.join(sql_string(p) for p in paths)
    return (f"read_csv([{values}], delim='\t', header=true, all_varchar=true, "
            "quote='', escape='', union_by_name=true, filename=true, "
            "strict_mode=true, ignore_errors=false)")


def scalar(con, query):
    return con.execute(query).fetchone()[0]


def require_no_rows(con, query, message):
    row = con.execute(query + ' LIMIT 1').fetchone()
    if row is not None:
        raise ValueError(f'{message}; example: {row}')


def make_table(con, name, query):
    started = time.monotonic()
    con.execute(f'CREATE TABLE {name} AS {query}')
    LOG.info('%s: %s rows (%.1fs)', name, f'{scalar(con, f"SELECT count(*) FROM {name}"):,}',
             time.monotonic() - started)


def collect_inputs(args):
    files = {
        'articles': discover(args.raw_dir, 'articles'),
        'comments': discover(args.raw_dir, 'comments'),
        'votes': discover(args.raw_dir, 'votes'),
        'titles': discover(args.titles_dir, 'articles', titles=True),
    }
    required = {
        'articles': ('Article_Id', *TOPIC_COLUMNS, 'Timestamp'),
        'comments': ('Comment_Id', 'Author_Id', 'Article_Id'),
        'votes': ('Comment_Id', 'Voter_Id', 'Pos', 'Neg'),
        'titles': ('Article_Id', 'Title'),
    }
    if not files['articles']:
        raise ValueError('No article TSV files found')
    coverage = []
    missing = []
    # Load all comment shards for the global ID lookup/deduplication. Vote files
    # are read only for requested years and their immediate predecessors.
    vote_years = set(args.years) | {y - 1 for y in args.years}
    files['votes'] = {k: p for k, p in files['votes'].items() if k[0] in vote_years}
    for year in sorted(set(args.years) | {y - 1 for y in args.years}):
        row = {'Year': year}
        for kind in files:
            months = sorted(m for y, m in files[kind] if y == year)
            complete = months == list(range(1, 13)) if kind in ('comments', 'votes') else months == [0]
            row[f'{kind}_months' if kind in ('comments', 'votes') else f'{kind}_present'] = (
                months if kind in ('comments', 'votes') else bool(months))
            row[f'{kind}_complete'] = complete
            if year in args.years and not complete:
                missing.append(f'{kind} {year}: {months or "no files"}')
        coverage.append(row)
    if missing and not args.allow_incomplete:
        raise ValueError('Incomplete requested years (12 monthly comment/vote files required):\n' +
                         '\n'.join(missing) + '\nUse --allow-incomplete only for an intentional partial-data run.')
    if missing:
        LOG.warning('Partial-data run: %s', '; '.join(missing))
    manifest = []
    for kind, mapping in files.items():
        for (year, month), path in sorted(mapping.items()):
            header(path, required[kind])
            stat = path.stat()
            manifest.append(dict(kind=kind, year=year, month=month, path=str(path),
                                 bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
    for kind, path in [('factions', args.factions), ('relocations', args.relocations),
                       ('topic_map', args.topic_map)]:
        if path is not None:
            stat = path.stat()
            manifest.append(dict(kind=kind, path=str(path.absolute()), bytes=stat.st_size,
                                 mtime_ns=stat.st_mtime_ns))
    return files, coverage, manifest


def load_articles(con, paths, audit):
    source = csv_source(paths)
    topics = ', '.join(f'trim(coalesce({sql_name(c)}, \'\')) AS {sql_name(c)}' for c in TOPIC_COLUMNS)
    make_table(con, 'article_raw', f"""
        SELECT trim(Article_Id) Article_Id, {topics},
               try_cast("Timestamp" AS DOUBLE) AS "Timestamp", f.Year
        FROM {source} r JOIN input_files f ON r.filename=f.Path AND f.Kind='articles'
    """)
    require_no_rows(con, f'SELECT Article_Id FROM article_raw WHERE NOT {valid_id("Article_Id")}',
                    'Missing article ID')
    for column in TOPIC_COLUMNS:
        con.execute(f'UPDATE article_raw SET {column}=\'\' WHERE NOT {valid_id(column)}')
    require_no_rows(con, 'SELECT * FROM article_raw WHERE Topic_1=\'\' OR '
                    '(Topic_2=\'\' AND Topic_3<>\'\')', 'Invalid article topic hierarchy')
    require_no_rows(con, '''SELECT Article_Id FROM article_raw GROUP BY Article_Id
        HAVING count(DISTINCT (Topic_1,Topic_2,Topic_3,Timestamp,Year))>1''',
                    'Conflicting metadata for the same article ID')
    audit['article_rows'] = scalar(con, 'SELECT count(*) FROM article_raw')
    make_table(con, 'article_original', 'SELECT DISTINCT * FROM article_raw')
    audit['duplicate_articles_removed'] = audit['article_rows'] - scalar(con, 'SELECT count(*) FROM article_original')
    con.execute('DROP TABLE article_raw')


def build_aliases(con, args, audit):
    """Reproduce tr_sgns.unify_relocated_topics without importing its stack."""
    periods = {}
    for *path, first, last in con.execute('''SELECT Topic_1,Topic_2,Topic_3,
            min(Timestamp),max(Timestamp) FROM article_original GROUP BY ALL''').fetchall():
        periods[tuple(path)] = (first, last)
    ids, id_paths = {}, {}

    def register(path, topic_id):
        topic_id = topic_id.strip()
        if not topic_id or (path in ids and ids[path] != topic_id) or (
                topic_id in id_paths and id_paths[topic_id] != path):
            raise ValueError(f'Inconsistent topic ID/path mapping: {topic_id!r}, {path}')
        ids[path], id_paths[topic_id] = topic_id, path

    if args.topic_map is not None:
        with args.topic_map.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not {'Topic_Id', *TOPIC_COLUMNS}.issubset(reader.fieldnames or []):
                raise ValueError('--topic-map needs Topic_Id, Topic_1, Topic_2, Topic_3')
            for row in reader:
                register(tuple(normalize_topic(row[c]) for c in TOPIC_COLUMNS), row['Topic_Id'])
    with args.relocations.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'relation', 'topic_path_a', 'topic_path_b'}.issubset(reader.fieldnames or []):
            raise ValueError('Relocation CSV needs relation, topic_path_a, topic_path_b')
        edges = []
        for row in reader:
            if row['relation'].strip() != 'taxonomy_relocation':
                continue
            left, right = decode_path(row['topic_path_a']), decode_path(row['topic_path_b'])
            edges.append((left, right))
            for side, path in [('a', left), ('b', right)]:
                if row.get(f'topic_id_{side}', '').strip():
                    register(path, row[f'topic_id_{side}'])
    parent = {p: p for p in periods}
    for left, right in edges:
        parent.setdefault(left, left)
        parent.setdefault(right, right)

    def find(path):
        while parent[path] != path:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    for left, right in edges:
        parent[find(right)] = find(left)
    groups = defaultdict(list)
    for path in parent:
        groups[find(path)].append(path)
        ids.setdefault(path, 'path:' + topic_path(path))
    canonical = {}
    aliases = []
    for group in groups.values():
        observed = [p for p in group if p in periods]
        if not observed:
            continue
        if len(group) > 1:
            if len(observed) != len(group):
                raise ValueError(f'Relocation paths absent from article inputs: {set(group)-set(observed)}. '
                                 'Supply the full article history to choose the same canonical path as the embeddings.')
            import math
            if any(v is None or not math.isfinite(v) for p in group for v in periods[p]):
                raise ValueError(f'Valid article timestamps required for relocation group {group}')
        latest = max(observed, key=lambda p: (*periods[p], ids[p])) if len(group) > 1 else observed[0]
        for path in observed:
            canonical[path] = latest
            aliases.append((ids[path], *path, ids[latest], topic_path(path), topic_path(latest),
                            len(group) > 1, *periods[path]))
    if len(set(ids.values())) != len(ids):
        raise ValueError('Topic ID collision; supply a consistent --topic-map')
    con.execute('''CREATE TABLE aliases(Original_Topic_Id VARCHAR, Topic_1 VARCHAR, Topic_2 VARCHAR,
        Topic_3 VARCHAR, Topic_Id VARCHAR, Original_Path VARCHAR, Canonical_Path VARCHAR,
        Merged BOOLEAN, First_Article_Timestamp DOUBLE, Last_Article_Timestamp DOUBLE)''')
    con.executemany('INSERT INTO aliases VALUES (?,?,?,?,?,?,?,?,?,?)', sorted(aliases))
    con.execute('''CREATE TABLE topics(Topic_Id VARCHAR, Topic_1 VARCHAR, Topic_2 VARCHAR,
        Topic_3 VARCHAR, Topic_Path VARCHAR, Label VARCHAR, Merged BOOLEAN,
        Source_Topic_Ids VARCHAR, Source_Paths VARCHAR)''')
    members = defaultdict(list)
    for path, latest in canonical.items():
        members[latest].append(path)
    rows = []
    for latest, sources in sorted(members.items()):
        sources.sort(key=lambda p: ids[p])
        rows.append((ids[latest], *latest, topic_path(latest),
                     ' / '.join(p for p in latest if p) + ('†' if len(sources) > 1 else ''),
                     len(sources) > 1, json.dumps([ids[p] for p in sources]),
                     json.dumps([topic_path(p) for p in sources], ensure_ascii=False)))
    con.executemany('INSERT INTO topics VALUES (?,?,?,?,?,?,?,?,?)', rows)
    make_table(con, 'articles', '''SELECT a.Article_Id,a.Year,m.Topic_Id
        FROM article_original a JOIN aliases m USING (Topic_1,Topic_2,Topic_3)''')
    audit.update(original_topics=len(periods), unified_topics=len(rows),
                 merged_topic_groups=sum(r[6] for r in rows), taxonomy_relocation_edges=len(edges),
                 topic_ids_with_embedding_mapping=sum(not r[0].startswith('path:') for r in rows))
    con.execute('DROP TABLE article_original')


def load_comments(con, paths, args, audit):
    if not paths:
        con.execute('CREATE TABLE comment_raw(Comment_Id VARCHAR,Author_Id VARCHAR,Article_Id VARCHAR,Year INTEGER)')
    else:
        make_table(con, 'comment_raw', f"""SELECT trim(Comment_Id) Comment_Id,
            trim(Author_Id) Author_Id,trim(Article_Id) Article_Id,f.Year
            FROM {csv_source(paths)} r JOIN input_files f ON r.filename=f.Path AND f.Kind='comments'""")
    audit['comment_rows'] = scalar(con, 'SELECT count(*) FROM comment_raw')
    valid = ' AND '.join(valid_id(c) for c in ('Comment_Id', 'Article_Id'))
    audit['comments_invalid_ids'] = scalar(con, f'SELECT count(*) FROM comment_raw WHERE NOT ({valid})')
    audit['comment_rows_without_author'] = scalar(con,
        f'SELECT count(*) FROM comment_raw WHERE {valid} AND NOT {valid_id("Author_Id")}')
    author = f'CASE WHEN {valid_id("Author_Id")} THEN Author_Id END'
    make_table(con, 'comment_grouped', f'''SELECT Comment_Id,min({author}) Author_Id,
        min(Article_Id) Article_Id,min(Year) AS Year,max(Year) Last_Source_Year,count(*) Copies,
        (coalesce(min({author})<>max({author}),false) OR min(Article_Id)<>max(Article_Id)) Conflicting
        FROM comment_raw WHERE {valid} GROUP BY Comment_Id''')
    require_no_rows(con, 'SELECT Comment_Id FROM comment_grouped WHERE Conflicting',
                    'Conflicting author/article for the same Comment_Id')
    audit['duplicate_comments_removed'] = scalar(con, 'SELECT coalesce(sum(Copies-1),0) FROM comment_grouped')
    audit['duplicate_comments_across_filename_years'] = scalar(con,
        'SELECT count(*) FROM comment_grouped WHERE Year<>Last_Source_Year')
    con.execute('DROP TABLE comment_raw')
    audit['comments_unmatched_articles'] = scalar(con, '''SELECT count(*) FROM comment_grouped c
        ANTI JOIN articles a USING (Article_Id)''')
    if audit['comments_unmatched_articles'] and args.strict_unmatched:
        raise ValueError(f'{audit["comments_unmatched_articles"]:,} unique comments have no article match. '
                         'Supply all article files, or omit --strict-unmatched to exclude and audit them.')
    audit['comment_article_filename_year_mismatches'] = scalar(con, '''SELECT count(*)
        FROM comment_grouped c JOIN articles a USING (Article_Id) WHERE c.Year<>a.Year''')
    make_table(con, 'comments', '''SELECT c.Comment_Id,c.Author_Id,c.Article_Id,c.Year,a.Topic_Id
        FROM comment_grouped c JOIN articles a USING (Article_Id)''')
    con.execute('DROP TABLE comment_grouped')
    make_table(con, 'commenter_activity', '''SELECT Topic_Id,Year,Author_Id User_Id,count(*) AS Comments
        FROM comments WHERE Author_Id IS NOT NULL GROUP BY Topic_Id,Year,Author_Id''')
    make_table(con, 'article_comment_counts', '''SELECT Topic_Id,Year,Article_Id,count(*) AS Comments
        FROM comments GROUP BY Topic_Id,Year,Article_Id''')
    audit['comments_retained'] = scalar(con, 'SELECT count(*) FROM comments')
    audit['retained_comments_without_author'] = scalar(con, 'SELECT count(*) FROM comments WHERE Author_Id IS NULL')
    con.execute('CHECKPOINT')


def load_votes(con, files, args, audit):
    con.execute('''CREATE TABLE voter_activity(Topic_Id VARCHAR,Year INTEGER,User_Id VARCHAR,
        Positive_Votes BIGINT,Negative_Votes BIGINT)''')
    audit['votes_by_year'] = []
    for year in sorted({y for y, _ in files}):
        paths = [p for (y, _), p in sorted(files.items()) if y == year]
        LOG.info('Reading votes for %d (%d files)', year, len(paths))
        make_table(con, 'vote_raw', f'''SELECT trim(Comment_Id) Comment_Id,trim(Voter_Id) Voter_Id,
            try_cast(Pos AS DOUBLE) Pos,try_cast(Neg AS DOUBLE) Neg FROM {csv_source(paths)}''')
        valid = valid_id('Comment_Id') + ' AND ' + valid_id('Voter_Id')
        counts = dict(Year=year, rows=scalar(con, 'SELECT count(*) FROM vote_raw'),
                      invalid_ids=scalar(con, f'SELECT count(*) FROM vote_raw WHERE NOT ({valid})'))
        require_no_rows(con, f'''SELECT * FROM vote_raw WHERE {valid} AND
            (Pos IS NULL OR Neg IS NULL OR Pos NOT IN (0,1) OR Neg NOT IN (0,1) OR Pos+Neg<>1)''',
                        f'Votes must have exactly one of Pos/Neg set to 1 ({year})')
        # One observed vote state per (comment,voter,filename year). Repeated
        # snapshots are duplicates; opposing states have no timestamp to resolve.
        make_table(con, 'vote_unique', f'''SELECT Comment_Id,Voter_Id,
            min(Pos)::BIGINT Pos,min(Neg)::BIGINT Neg,max(Pos) Max_Pos,max(Neg) Max_Neg,
            count(*) Copies FROM vote_raw WHERE {valid} GROUP BY Comment_Id,Voter_Id''')
        require_no_rows(con, 'SELECT Comment_Id,Voter_Id FROM vote_unique WHERE Pos<>Max_Pos OR Neg<>Max_Neg',
                        f'Conflicting vote polarity without a timestamp ({year})')
        counts['duplicates_removed'] = scalar(con, 'SELECT coalesce(sum(Copies-1),0) FROM vote_unique')
        con.execute('DROP TABLE vote_raw')
        # Build the large comment-ID join once per vote year, then reuse it for
        # audits and user aggregates rather than rebuilding it for every count.
        make_table(con, 'vote_matched', '''SELECT v.Voter_Id,v.Pos,v.Neg,c.Topic_Id,c.Year Comment_Year
            FROM vote_unique v LEFT JOIN comments c USING (Comment_Id)''')
        con.execute('DROP TABLE vote_unique')
        counts['unmatched_comments'] = scalar(con, 'SELECT count(*) FROM vote_matched WHERE Topic_Id IS NULL')
        if counts['unmatched_comments'] and args.strict_unmatched:
            raise ValueError(f'{counts["unmatched_comments"]:,} votes in {year} have no retained comment match. '
                             'Supply the full comment history, or omit --strict-unmatched to exclude and audit them.')
        counts['vote_comment_filename_year_mismatches'] = scalar(con, f'''SELECT count(*)
            FROM vote_matched WHERE Topic_Id IS NOT NULL AND Comment_Year<>{year}''')
        counts['retained'] = scalar(con, 'SELECT count(*) FROM vote_matched WHERE Topic_Id IS NOT NULL')
        con.execute(f'''INSERT INTO voter_activity SELECT Topic_Id,{year},Voter_Id,sum(Pos),sum(Neg)
            FROM vote_matched WHERE Topic_Id IS NOT NULL GROUP BY Topic_Id,Voter_Id''')
        con.execute('DROP TABLE vote_matched')
        con.execute('CHECKPOINT')
        audit['votes_by_year'].append(counts)
    audit['votes_retained'] = sum(r['retained'] for r in audit['votes_by_year'])


def load_factions(con, path, audit):
    header(path, ('userid', 'membership'))
    make_table(con, 'faction_raw', f'''SELECT trim(userid) User_Id,trim(membership) membership
        FROM {csv_source([path])}''')
    require_no_rows(con, f'''SELECT * FROM faction_raw WHERE NOT {valid_id('User_Id')}
        OR membership IS NULL OR membership NOT IN ('1','2')''', 'Invalid faction membership or user ID')
    require_no_rows(con, '''SELECT User_Id FROM faction_raw GROUP BY User_Id
        HAVING count(DISTINCT membership)>1''', 'User belongs to conflicting factions')
    make_table(con, 'factions', 'SELECT DISTINCT User_Id,membership::INTEGER Faction FROM faction_raw')
    audit['duplicate_faction_rows_removed'] = scalar(con, 'SELECT count(*) FROM faction_raw') - scalar(con, 'SELECT count(*) FROM factions')
    con.execute('DROP TABLE faction_raw')


def aggregate(con, coverage, years):
    con.execute('CREATE TABLE requested_years(Year INTEGER)')
    con.executemany('INSERT INTO requested_years VALUES (?)', [(y,) for y in years])
    con.execute('''CREATE TABLE coverage(Year INTEGER,Articles_Complete BOOLEAN,
        Comments_Complete BOOLEAN,Votes_Complete BOOLEAN,Titles_Complete BOOLEAN)''')
    con.executemany('INSERT INTO coverage VALUES (?,?,?,?,?)', [
        (r['Year'], r['articles_complete'], r['comments_complete'], r['votes_complete'], r['titles_complete'])
        for r in coverage])
    make_table(con, 'participation', '''SELECT coalesce(c.Topic_Id,v.Topic_Id) Topic_Id,
        coalesce(c.Year,v.Year) AS Year,coalesce(c.User_Id,v.User_Id) User_Id,
        coalesce(c.Comments,0) AS Comments,coalesce(v.Positive_Votes,0) Positive_Votes,
        coalesce(v.Negative_Votes,0) Negative_Votes
        FROM commenter_activity c FULL OUTER JOIN voter_activity v USING (Topic_Id,Year,User_Id)''')
    faction_counts = []
    for population, condition in [('Commenters', 'c.Comments>0'),
                                  ('Voters', 'c.Positive_Votes+c.Negative_Votes>0'),
                                  ('Participants', 'true')]:
        for label, predicate in [('Unlabelled', 'f.Faction IS NULL'),
                                 ('Faction_1', 'f.Faction=1'), ('Faction_2', 'f.Faction=2')]:
            faction_counts.append(f'count(*) FILTER (WHERE {condition} AND {predicate}) AS {population}_{label}')
    make_table(con, 'user_metrics', f'''SELECT c.Topic_Id,c.Year,
        count(*) Participants,
        count(*) FILTER (WHERE c.Comments>0) Commenters,
        count(*) FILTER (WHERE c.Comments>0 AND coalesce(p.Comments,0)=0) New_Commenters,
        count(*) FILTER (WHERE c.Comments>0 AND p.Comments>0) Returning_Commenters,
        count(*) FILTER (WHERE c.Comments>0 AND coalesce(p.Comments,0)=0
            AND p.Positive_Votes+p.Negative_Votes>0) Activated_Users,
        count(*) FILTER (WHERE c.Positive_Votes+c.Negative_Votes>0) Voters,
        sum(c.Positive_Votes) Positive_Votes,sum(c.Negative_Votes) Negative_Votes,
        count(*) FILTER (WHERE c.Positive_Votes+c.Negative_Votes>0 AND c.Comments=0) Vote_Only_Users,
        count(*) FILTER (WHERE c.Positive_Votes+c.Negative_Votes>0 AND c.Comments>0) Commenting_Voters,
        count(*) FILTER (WHERE c.Positive_Votes+c.Negative_Votes>0 AND c.Comments=0
            AND p.Comments>0) Deactivated_Users,
        sum(c.Comments) AS Known_Author_Comments,{','.join(faction_counts)}
        FROM participation c LEFT JOIN participation p
            ON c.Topic_Id=p.Topic_Id AND c.User_Id=p.User_Id AND p.Year=c.Year-1
        LEFT JOIN factions f ON c.User_Id=f.User_Id
        GROUP BY c.Topic_Id,c.Year''')
    make_table(con, 'concentration', '''WITH ranked AS (
        SELECT *,row_number() OVER (PARTITION BY Topic_Id,Year ORDER BY Comments DESC,User_Id) AS Rank,
            count(*) OVER (PARTITION BY Topic_Id,Year) N
        FROM commenter_activity)
        SELECT Topic_Id,Year,max((N+9)//10) Top_10pct_Users,
            sum(Comments) FILTER (WHERE Rank<=(N+9)//10) Top_10pct_Comments
        FROM ranked GROUP BY Topic_Id,Year''')
    zeros = ['Participants', 'Commenters', 'Voters', 'Positive_Votes', 'Negative_Votes',
             'Vote_Only_Users', 'Commenting_Voters', 'Known_Author_Comments']
    zeros += [f'{population}_{label}' for population in ('Commenters', 'Voters', 'Participants')
              for label in ('Unlabelled', 'Faction_1', 'Faction_2')]
    zero_expr = ','.join(f'coalesce(u.{c},0) AS {c}' for c in zeros)
    # New/returning require complete comment files at both endpoints. Activation
    # also needs last year's votes; deactivation needs this year's votes.
    complete_comments = 'cv.Comments_Complete AND coalesce(pv.Comments_Complete,false)'
    transitions = [
        f'CASE WHEN {complete_comments} THEN coalesce(u.New_Commenters,0) END New_Commenters',
        f'CASE WHEN {complete_comments} THEN coalesce(u.Returning_Commenters,0) END Returning_Commenters',
        f'CASE WHEN {complete_comments} AND coalesce(pv.Votes_Complete,false) '
        'THEN coalesce(u.Activated_Users,0) END Activated_Users',
        f'CASE WHEN {complete_comments} AND cv.Votes_Complete '
        'THEN coalesce(u.Deactivated_Users,0) END Deactivated_Users',
    ]
    make_table(con, 'metrics_base', f'''SELECT t.*,y.Year,
        cv.Articles_Complete,cv.Comments_Complete,cv.Votes_Complete,cv.Titles_Complete,
        coalesce(pv.Comments_Complete,false) Previous_Year_Comments_Complete,
        coalesce(pv.Votes_Complete,false) Previous_Year_Votes_Complete,
        coalesce(a.Articles,0) Articles,{zero_expr},{','.join(transitions)},
        coalesce(ct.Comments,0) AS Comments,
        coalesce(ct.Comments,0)-coalesce(u.Known_Author_Comments,0) Comments_Without_Known_Author,
        coalesce(u.Known_Author_Comments,0)::DOUBLE/nullif(ct.Comments,0) Comment_Author_Coverage,
        ct.Comments::DOUBLE/nullif(u.Commenters,0) Comments_Per_User,
        u.Known_Author_Comments::DOUBLE/nullif(u.Commenters,0) Known_Author_Comments_Per_User,
        coalesce(ct.Comments,0)::DOUBLE/nullif(a.Articles,0) Comments_Per_Article,
        coalesce(k.Top_10pct_Users,0) Top_10pct_Users,
        coalesce(k.Top_10pct_Comments,0) Top_10pct_Comments,
        coalesce(k.Top_10pct_Comments,0)::DOUBLE/nullif(ct.Comments,0) Top_10pct_Comment_Share
        FROM topics t CROSS JOIN requested_years y
        JOIN coverage cv ON cv.Year=y.Year LEFT JOIN coverage pv ON pv.Year=y.Year-1
        LEFT JOIN (SELECT Topic_Id,Year,count(*) Articles FROM articles GROUP BY Topic_Id,Year) a
            ON a.Topic_Id=t.Topic_Id AND a.Year=y.Year
        LEFT JOIN user_metrics u ON u.Topic_Id=t.Topic_Id AND u.Year=y.Year
        LEFT JOIN (SELECT Topic_Id,Year,sum(Comments) AS Comments FROM article_comment_counts GROUP BY Topic_Id,Year) ct
            ON ct.Topic_Id=t.Topic_Id AND ct.Year=y.Year
        LEFT JOIN concentration k ON k.Topic_Id=t.Topic_Id AND k.Year=y.Year''')


def add_titles(con, paths, audit):
    if paths:
        make_table(con, 'title_raw', f'''SELECT trim(Article_Id) Article_Id,trim(coalesce(Title,'')) Title
            FROM {csv_source(paths)}''')
        require_no_rows(con, f'SELECT * FROM title_raw WHERE NOT {valid_id("Article_Id")}',
                        'Missing article ID in title files')
        con.execute(f'UPDATE title_raw SET Title=\'\' WHERE NOT {valid_id("Title")}')
        require_no_rows(con, '''SELECT Article_Id FROM title_raw WHERE Title<>'' GROUP BY Article_Id
            HAVING count(DISTINCT Title)>1''', 'Conflicting titles for an article ID')
        make_table(con, 'titles', 'SELECT Article_Id,max(Title) Title FROM title_raw GROUP BY Article_Id')
        audit['duplicate_title_rows_removed'] = scalar(con, 'SELECT count(*) FROM title_raw') - scalar(con, 'SELECT count(*) FROM titles')
        con.execute('DROP TABLE title_raw')
    else:
        con.execute('CREATE TABLE titles(Article_Id VARCHAR,Title VARCHAR)')
        audit['duplicate_title_rows_removed'] = 0
    # Include zero-comment articles. If input filename years disagree between
    # articles and comments, retain the explicitly requested filename convention
    # and include the commented-on article in that year's ranking as well.
    make_table(con, 'top_articles', '''WITH candidates AS (
        SELECT Topic_Id,Year,Article_Id FROM articles
        UNION SELECT Topic_Id,Year,Article_Id FROM article_comment_counts), ranked AS (
        SELECT c.Topic_Id,c.Year,c.Article_Id,coalesce(t.Title,'') Title,
            coalesce(n.Comments,0) AS Comments,
            row_number() OVER (PARTITION BY c.Topic_Id,c.Year
                ORDER BY coalesce(n.Comments,0) DESC,c.Article_Id) AS Rank
        FROM candidates c JOIN requested_years y ON c.Year=y.Year
        LEFT JOIN article_comment_counts n
            ON n.Topic_Id=c.Topic_Id AND n.Year=c.Year AND n.Article_Id=c.Article_Id
        LEFT JOIN titles t ON t.Article_Id=c.Article_Id)
        SELECT r.*,m.Topic_Path,m.Label,Title='' Title_Missing
        FROM ranked r JOIN topics m USING (Topic_Id) WHERE Rank<=5''')
    audit['top_article_titles_missing'] = scalar(con, 'SELECT count(*) FROM top_articles WHERE Title_Missing')
    columns = []
    for rank in range(1, 6):
        for column in ('Article_Id', 'Title', 'Comments'):
            columns.append(f'max(CASE WHEN Rank={rank} THEN {column} END) Top_{rank}_{column}')
    make_table(con, 'metrics', f'''SELECT b.*,p.* EXCLUDE (Topic_Id,Year) FROM metrics_base b
        LEFT JOIN (SELECT Topic_Id,Year,{','.join(columns)} FROM top_articles GROUP BY Topic_Id,Year) p
        USING (Topic_Id,Year)''')


def verify(con):
    require_no_rows(con, '''SELECT Topic_Id,Year FROM metrics WHERE
        (New_Commenters IS NOT NULL AND Commenters<>New_Commenters+Returning_Commenters)
        OR Voters<>Vote_Only_Users+Commenting_Voters
        OR Participants<>Commenters+Vote_Only_Users
        OR Commenters<>Commenters_Unlabelled+Commenters_Faction_1+Commenters_Faction_2
        OR Voters<>Voters_Unlabelled+Voters_Faction_1+Voters_Faction_2
        OR Participants<>Participants_Unlabelled+Participants_Faction_1+Participants_Faction_2
        OR Activated_Users>New_Commenters OR Deactivated_Users>Vote_Only_Users
        OR Comments<>Known_Author_Comments+Comments_Without_Known_Author
        OR Top_10pct_Comments>Comments OR Top_10pct_Users>Commenters
        OR Top_10pct_Comment_Share NOT BETWEEN 0 AND 1''', 'Metric consistency check failed')
    require_no_rows(con, '''SELECT Topic_Id,Year FROM metrics GROUP BY Topic_Id,Year
        HAVING count(*)<>1''', 'Duplicate topic/year output')


def write_outputs(con, output, audit):
    with tempfile.TemporaryDirectory(prefix='.export-', dir=output) as staging:
        staging = Path(staging)
        for name, query, options in [
            ('topic_year_metrics.csv', 'SELECT * FROM metrics ORDER BY Topic_Id,Year', 'FORMAT CSV, HEADER true'),
            ('topic_year_metrics.parquet', 'SELECT * FROM metrics ORDER BY Topic_Id,Year', "FORMAT PARQUET, COMPRESSION ZSTD"),
            ('top_articles.csv', 'SELECT * FROM top_articles ORDER BY Topic_Id,Year,Rank', 'FORMAT CSV, HEADER true'),
            ('topic_aliases.csv', 'SELECT * FROM aliases ORDER BY Original_Topic_Id', 'FORMAT CSV, HEADER true'),
        ]:
            con.execute(f'COPY ({query}) TO {sql_string(staging / name)} ({options})')
        audit['output_rows'] = scalar(con, 'SELECT count(*) FROM metrics')
        audit['output_schema'] = [dict(name=r[0], type=r[1]) for r in con.execute('DESCRIBE metrics').fetchall()]
        (staging / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        for name in OUTPUTS:  # audit.json is the final completion marker.
            (staging / name).replace(output / name)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--raw-dir', type=Path, default=RAW_DIR)
    parser.add_argument('--titles-dir', type=Path, default=TITLES_DIR)
    parser.add_argument('--relocations', type=Path, default=RELOCATIONS)
    parser.add_argument('--factions', type=Path, help='Default: RAW_DIR/faction_users.tsv')
    default_map = Path(__file__).resolve().parents[1] / 'data/processed/top_1000_topics.csv'
    parser.add_argument('--topic-map', type=Path, default=default_map if default_map.is_file() else None,
                        help='Optional original Topic_Id/path CSV; auto-detected in a project checkout')
    parser.add_argument('--years', nargs='+', type=int, default=list(range(2013, 2023)),
                        help='Output years; available previous-year files are automatically included for transitions')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--work-dir', type=Path,
                        help='Parent for a unique working database/spill directory; default: OUTPUT_DIR/.work')
    parser.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    parser.add_argument('--memory-limit', default='32GB', help='DuckDB memory budget; leave headroom in the Slurm allocation')
    parser.add_argument('--max-temp-size', default='500GB', help='Maximum DuckDB spill space; database files use additional space')
    parser.add_argument('--allow-incomplete', action='store_true', help='Allow missing monthly/yearly inputs and flag partial output')
    parser.add_argument('--strict-unmatched', action='store_true', help='Fail on unmatched comments/votes (default: exclude and audit them)')
    parser.add_argument('--keep-work', action='store_true', help='Retain the working database after success (always retained on failure)')
    parser.add_argument('--overwrite', action='store_true', help='Replace previous output files after a successful computation')
    args = parser.parse_args(argv)
    args.years = sorted(set(args.years))
    args.factions = args.factions or args.raw_dir / 'faction_users.tsv'
    if args.threads < 1 or not args.years or not all(1900 <= y <= 2100 for y in args.years):
        parser.error('Use positive --threads and valid four-digit --years')
    return args


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    try:
        import duckdb
    except ImportError as exc:
        raise SystemExit("Install the sole dependency first: python3 -m pip install 'duckdb>=1.4,<2'") from exc
    version = tuple(int(v) for v in duckdb.__version__.split('.')[:2])
    if not (1, 4) <= version < (2, 0):
        raise ValueError(f'Expected DuckDB >=1.4,<2; found {duckdb.__version__}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    existing = [name for name in OUTPUTS if (args.output_dir / name).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f'Output files already exist: {existing}. Use --overwrite to replace them.')
    files, coverage, manifest = collect_inputs(args)
    work_parent = args.work_dir or args.output_dir / '.work'
    work_parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='topic-year-', dir=work_parent))
    LOG.info('Working database and spill directory: %s', work)
    con = duckdb.connect(str(work / 'metrics.duckdb'))
    started = time.monotonic()
    audit = dict(started_utc=datetime.now(timezone.utc).isoformat(),
                 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 python=sys.version, duckdb=duckdb.__version__, years=args.years,
                 arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                 inputs=manifest, coverage=coverage,
                 definitions=dict(year='filename year; timestamps do not assign observation years',
                     new_commenter='comments this year, no comments in preceding calendar year; includes returning-after-gap users',
                     activated='commenter this year; voter and non-commenter in preceding calendar year',
                     deactivated='voter and non-commenter this year; commenter in preceding calendar year',
                     first_year='transition metrics null unless required previous-year inputs are complete',
                     comment_dedup='global Comment_Id; conflicting author/article fails; earliest filename year wins duplicate year conflicts',
                     vote_dedup='Comment_Id,Voter_Id,filename year; repeated same polarity removed, conflicting polarity fails',
                     factions='fixed labels; separate commenter, voter, and union-of-participants populations',
                     concentration='top ceil(0.10 * commenters) by comment count; share in [0,1]',
                     missing_ids='comments require valid comment/article IDs; missing authors retained in comment totals and vote lookup, excluded from user identities; votes require comment/voter IDs',
                     topics='exact article paths, merged over connected taxonomy_relocation components; no ancestor rollup'))
    succeeded = False
    try:
        for setting, value in [('threads', args.threads), ('memory_limit', args.memory_limit),
                               ('temp_directory', str(work / 'spill')), ('max_temp_directory_size', args.max_temp_size),
                               ('preserve_insertion_order', False)]:
            con.execute(f'SET {setting} = {sql_string(value) if isinstance(value, str) else str(value).lower()}')
        con.execute('CREATE TABLE input_files(Path VARCHAR,Kind VARCHAR,Year INTEGER)')
        con.executemany('INSERT INTO input_files VALUES (?,?,?)', [
            (str(p), kind, y) for kind, mapping in files.items() for (y, _), p in mapping.items()])
        load_articles(con, list(files['articles'].values()), audit)
        build_aliases(con, args, audit)
        load_comments(con, list(files['comments'].values()), args, audit)
        load_votes(con, files['votes'], args, audit)
        load_factions(con, args.factions, audit)
        aggregate(con, coverage, args.years)
        add_titles(con, list(files['titles'].values()), audit)
        verify(con)
        audit['elapsed_seconds'] = round(time.monotonic() - started, 3)
        audit['completed_utc'] = datetime.now(timezone.utc).isoformat()
        write_outputs(con, args.output_dir, audit)
        succeeded = True
        LOG.info('Finished: %s topic/year rows in %s (%.1f minutes)',
                 f'{audit["output_rows"]:,}', args.output_dir, audit['elapsed_seconds'] / 60)
        for key in ('comments_unmatched_articles', 'comment_article_filename_year_mismatches',
                    'duplicate_comments_across_filename_years', 'retained_comments_without_author', 'top_article_titles_missing'):
            if audit.get(key):
                LOG.warning('%s: %s; see audit.json', key, f'{audit[key]:,}')
        for key in ('unmatched_comments', 'vote_comment_filename_year_mismatches'):
            count = sum(r[key] for r in audit['votes_by_year'])
            if count:
                LOG.warning('votes_%s: %s; see audit.json', key, f'{count:,}')
    finally:
        con.close()
        if succeeded and not args.keep_work:
            shutil.rmtree(work)
        else:
            LOG.info('Retained working files: %s', work)


if __name__ == '__main__':
    main()
