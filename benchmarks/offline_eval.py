"""Offline evaluation of a frozen pair of rankings. See --help for the input format."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

FIELDS = ('query_id', 'image_id', 'relevant')
METHODS = ('exact', 'hnsw')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_id(value):
    return isinstance(value, str) and bool(value) and value == value.strip() and not any(
        char in value for char in '\t\r\n')


def load_run(path, k):
    run = json.loads(path.read_text(encoding='utf-8-sig'))
    require(isinstance(run, dict) and valid_id(run.get('snapshot_id')), 'Missing snapshot_id')
    items = run.get('queries')
    require(isinstance(items, list) and items, 'Expected a nonempty queries array')
    queries = {}
    for item in items:
        require(isinstance(item, dict) and valid_id(item.get('query_id')), 'Invalid query_id')
        query = item['query_id']
        require(query not in queries, f'Duplicate query_id: {query}')
        require(isinstance(item.get('text'), str) and item['text'].strip(), f'Missing query text: {query}')
        for method in METHODS:
            result = item.get(method)
            require(isinstance(result, dict), f'Missing {method} results: {query}')
            ids = result.get('image_ids')
            require(isinstance(ids, list) and len(ids) >= k and all(map(valid_id, ids)),
                    f'{query}/{method}: expected at least {k} valid string image IDs')
            require(len(set(ids)) == len(ids), f'{query}/{method}: duplicate ranked image IDs')
            timings = result.get('latency_ms', [])
            require(isinstance(timings, list) and all(type(ms) in (float, int) and
                    math.isfinite(ms) and ms >= 0 for ms in timings), f'{query}/{method}: invalid latency_ms')
        require(len(item['exact'].get('latency_ms', [])) == len(item['hnsw'].get('latency_ms', [])),
                f'{query}: provide equally many timing samples for both methods')
        queries[query] = item
    return run['snapshot_id'], queries


def pools(queries, k):
    return {query: set(item['exact']['image_ids'][:k]) | set(item['hnsw']['image_ids'][:k])
            for query, item in queries.items()}


def prepare(output, candidates, seed):
    with output.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(FIELDS)
        for query, ids in sorted(candidates.items()):
            def blind_order(image):
                key = json.dumps([seed, query, image], ensure_ascii=False)
                return hashlib.sha256(key.encode('utf-8')).digest(), image
            writer.writerows((query, image, '') for image in sorted(ids, key=blind_order))


def import_labels(path, candidates):
    labels = {query: {} for query in candidates}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.DictReader(stream, delimiter='\t')
        require(rows.fieldnames == list(FIELDS), 'Expected query_id, image_id, relevant TSV header')
        for row in rows:
            prefix = f'Label line {rows.line_num}'
            require(len(row) == len(FIELDS) and None not in row.values(), f'{prefix}: invalid field count')
            query, image, value = (row[name].strip() for name in FIELDS)
            require(image in candidates.get(query, ()), f'{prefix}: pair is outside the candidate pool')
            require(image not in labels[query], f'{prefix}: duplicate pair')
            require(value in ('', '0', '1'), f'{prefix}: relevant must be blank, 0 or 1')
            labels[query][image] = int(value) if value else None
    return labels


def latency_summary(samples):
    ordered = sorted(samples)
    return {'samples': len(ordered), 'p50_ms': ordered[math.ceil(len(ordered) * .5) - 1],
            'p95_ms': ordered[math.ceil(len(ordered) * .95) - 1]} if ordered else None


def evaluate(snapshot, queries, candidates, labels, k):
    per_query = {}
    groups = {'has_relevant': [], 'no_relevant': [], 'pending_review': []}
    for query, item in sorted(queries.items()):
        judged = {image: value for image, value in labels[query].items() if value is not None}
        relevant = sum(judged.values())
        pending = len(candidates[query]) - len(judged)
        group = 'has_relevant' if relevant else ('pending_review' if pending else 'no_relevant')
        groups[group].append(query)
        ranks = {method: set(item[method]['image_ids'][:k]) for method in METHODS}
        per_query[query] = {
            'judged': len(judged), 'relevant': relevant, 'unjudged': pending, 'group': group,
            'pool_relevant_fraction_among_judged': relevant / len(judged) if judged else None,
            'hnsw_recall_against_exact_at_k': len(ranks['exact'] & ranks['hnsw']) / k,
            'methods': {method: {
                'judged_at_k': len(ids & judged.keys()),
                'precision_at_k': sum(judged[image] for image in ids) / k if ids <= judged.keys() else None,
            } for method, ids in ranks.items()},
        }
    comparable = [query for query in groups['has_relevant'] if all(
        per_query[query]['methods'][method]['judged_at_k'] == k for method in METHODS)]
    return {
        'snapshot_id': snapshot, 'k': k, 'per_query': per_query, 'query_groups': groups,
        'precision_comparable_queries': comparable,
        'macro_precision_at_k': {method: mean(per_query[q]['methods'][method]['precision_at_k']
                                             for q in comparable) if comparable else None
                                 for method in METHODS},
        'mean_hnsw_recall_against_exact_at_k': mean(
            item['hnsw_recall_against_exact_at_k'] for item in per_query.values()),
        'latency': {method: latency_summary(ms for item in queries.values()
                                            for ms in item[method].get('latency_ms', [])) for method in METHODS},
    }


def main():
    parser = argparse.ArgumentParser(
        description='Prepare blind labels and evaluate frozen exact/HNSW rankings (Python standard library only).',
        epilog='Rankings JSON: {"snapshot_id":"...", "queries":[{"query_id":"q1", "text":"...", '
               '"exact":{"image_ids":["..."],"latency_ms":[...]}, "hnsw":{...}}]}. '
               'Use the same rankings file and K for both commands. Timing samples are optional, measured after warmup.')
    parser.add_argument('command', choices=('prepare', 'evaluate'))
    parser.add_argument('rankings', type=Path)
    parser.add_argument('labels', type=Path, help='Output TSV for prepare, completed TSV input for evaluate')
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--seed', default='picmind-v1', help='Deterministic blind order seed for prepare')
    args = parser.parse_args()
    try:
        require(args.k > 0, 'K must be positive')
        snapshot, queries = load_run(args.rankings, args.k)
        candidates = pools(queries, args.k)
        if args.command == 'prepare':
            prepare(args.labels, candidates, args.seed)
            print(f'{len(queries)} queries, {sum(map(len, candidates.values()))} pairs')
        else:
            labels = import_labels(args.labels, candidates)
            print(json.dumps(evaluate(snapshot, queries, candidates, labels, args.k), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
