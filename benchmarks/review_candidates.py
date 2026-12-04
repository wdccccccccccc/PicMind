"""Summarize benchmark CSV after inspecting its schema manually."""
import argparse
import csv
from collections import defaultdict
from math import ceil
from statistics import mean
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Group numeric benchmark CSV columns and compute their means.")
    parser.add_argument('input', type=Path)
    parser.add_argument('--group', nargs='+', required=True)
    parser.add_argument('--value', nargs='+', required=True)
    parser.add_argument('--scope', default='query')
    parser.add_argument('--unique', nargs='+', default=[])
    args = parser.parse_args()
    seen = set()
    values = defaultdict(lambda: defaultdict(list))
    with args.input.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['scope'] != args.scope:
                continue
            key = tuple(row[column] for column in args.group)
            sample = key + tuple(row[column] for column in args.unique)
            if args.unique and sample in seen:
                continue
            seen.add(sample)
            for column in args.value:
                if row[column]:
                    values[key][column].append(float(row[column]))
    for key, columns in sorted(values.items()):
        metrics = []
        for column in args.value:
            samples = sorted(columns[column])
            if not samples:
                continue
            metrics.append(f'{column}={mean(samples):.6g}')
            if column.endswith('_ms'):
                metrics.append(f'p50_{column}={samples[ceil(0.50 * len(samples)) - 1]:.6g}')
                metrics.append(f'p95_{column}={samples[ceil(0.95 * len(samples)) - 1]:.6g}')
        print(*key, *metrics)


if __name__ == '__main__':
    main()
