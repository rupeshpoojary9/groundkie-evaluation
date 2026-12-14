"""Check the scorer fixture and regenerate the published paired statistics."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from groundkie.scorer import score_all

ROOT = Path(__file__).resolve().parent


def read_csv(name):
    with (ROOT / 'data' / name).open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def statistics(rows, comparator):
    counts = Counter()
    clusters = {}
    for row in rows:
        hits = (int(row['groundkie_hit']), int(row[comparator]))
        counts[hits] += 1
        group = int(row['layout_group'])
        delta, size = clusters.get(group, (0, 0))
        clusters[group] = (delta + hits[0] - hits[1], size + 1)
    cluster_data = np.array([clusters[group] for group in sorted(clusters)])
    rng = np.random.default_rng(7919)
    differences = []
    for _ in range(100):
        draw = rng.integers(len(clusters), size=(100, len(clusters)))
        summed = cluster_data[draw].sum(axis=1)
        differences.extend(100.0 * summed[:, 0] / summed[:, 1])
    return {
        'n': len(rows), 'both': counts[1, 1], 'groundkie_only': counts[1, 0],
        'generator_only': counts[0, 1], 'neither': counts[0, 0],
        'difference_pp': 100 * (counts[1, 0] - counts[0, 1]) / len(rows),
        'ci95_layout_clusters': np.percentile(differences, [2.5, 97.5]).tolist(),
    }


def main():
    doc = json.loads((ROOT / 'fixtures/documents.jsonl').read_text())
    predictions = json.loads((ROOT / 'fixtures/predictions.json').read_text())
    actual = score_all([doc], predictions)
    for metric, expected in {'Acc_g': 0.5, 'raw_value_acc': 1.0, 'cell_f1': 0.5, 'row_f1': 0.0}.items():
        require(actual[metric] == expected, f'Synthetic fixture: {metric}')
    rows = read_csv('docile_present_header_hits.csv')
    keys = {str(seed): {r['query'] for r in rows if r['seed'] == str(seed)} for seed in (17, 29, 43)}
    require(len(rows) == 11796 and len(keys['17']) == 3932 and keys['17'] == keys['29'] == keys['43'], 'Paired query IDs')
    identities = {(r['query'], r['layout_group']) for r in rows}
    require(len(identities) == 3932 and len({g for _, g in identities}) == 167, 'Layout groups')
    bits = ('both_returned_same_correct_value', 'groundkie_hit', 'generator_hit', 'generator_replay_hit')
    require(all(r[col] in ('0', '1') for r in rows for col in bits), 'Non-binary outcome')
    expected = json.loads((ROOT / 'data/check_values.json').read_text())
    counts = read_csv('docile_header_totals.csv')
    for seed in keys:
        cohort = [r for r in rows if r['seed'] == seed]
        require(len(cohort) == len(keys[seed]), f'Duplicate rows, seed {seed}')
        for rec in (t for t in counts if t['seed'] == seed):
            observed = sum(int(r[rec['system'] + '_hit']) for r in cohort)
            require(int(rec['n_present']) == len(cohort) and int(rec['present_hits']) == observed, 'Present count')
            require(int(rec['n_all']) == int(rec['n_present']) + int(rec['n_absent']) == 12741, 'Query count')
            require(int(rec['all_hits']) == observed + int(rec['absent_hits']), 'All-query hit total')
        for population in ('all_present', 'same_value_subset'):
            subset = cohort if population == 'all_present' else [r for r in cohort if r['both_returned_same_correct_value'] == '1']
            for metric, comparator in [('grounded', 'generator_hit'), ('grounded_replay', 'generator_replay_hit')]:
                result = statistics(subset, comparator)
                record = expected[seed][population][metric]
                for key in ('n', 'both', 'groundkie_only', 'generator_only', 'neither'):
                    require(result[key] == record[key], f'{seed} {population} {metric} {key}')
                require(math.isclose(result['difference_pp'], record['difference_pp'], abs_tol=1e-10), 'Difference')
                ci = result['ci95_layout_clusters']
                require(np.allclose(ci, record['ci95_layout_clusters'], atol=1e-10, rtol=0), 'Layout-cluster interval')
                print(f"{seed} {population:17} {metric:16} {result['difference_pp']:+.2f} pp [{ci[0]:+.2f}, {ci[1]:+.2f}]")
    print('Verified synthetic scorer outputs, 11,796 paired rows, aggregate counts and 12 layout-cluster intervals.')


if __name__ == '__main__':
    main()
