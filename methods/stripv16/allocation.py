"""Exact common-progress count scan, with no score-per-byte ranking."""
import math
from fractions import Fraction

import numpy as np

from methods.stripv15.runtime import savings_table
from .lowbit import geometry, projection_bytes, FAMILIES


def make_tables(originals, config, original_bytes):
    g = geometry(config)
    m, n, h, q, repeat = g['mlp'], g['kvwidth'], g['hidden'], g['qwidth'], g['repeat']
    layer_tables = []
    for source in originals:
        original = sum(value.numel() * value.element_size() for value in source['mlp'].state_dict().values())
        mlp = np.array([original - saving + 4 * k for k, saving in enumerate(savings_table(source['mlp'], bits=1))], dtype=np.int64)
        qk = np.array([projection_bytes(q, h, repeat * k, 0) + projection_bytes(n, h, k, 0) + 4 * k
                       for k in range(n + 1)], dtype=np.int64)
        vo = np.array([projection_bytes(n, h, k, 0) + projection_bytes(h, q, repeat * k, 1) + 4 * k
                       for k in range(n + 1)], dtype=np.int64)
        layer_tables.append(dict(mlp=mlp, qk=qk, vo=vo))
    fractions = sorted({Fraction(k, width) for width in (m, n) for k in range(width + 1)})
    counts = np.array([[theta.numerator * width // theta.denominator for width in (m, n, n)]
                       for theta in fractions], dtype=np.int32)
    fixed = original_bytes - sum(int(row[family][0]) for row in layer_tables for family in FAMILIES)
    curve = np.full(len(counts), fixed, dtype=np.int64)
    for row in layer_tables:
        for j, family in enumerate(FAMILIES):
            curve += row[family][counts[:, j]]
    return dict(layers=layer_tables, counts=counts, curve=curve,
                fractions=[(theta.numerator, theta.denominator) for theta in fractions])


def select_increment(scores, memberships, tables, before, saving, previous_index=0, tolerance=.005):
    curve = tables['curve']
    reserve = min(1048576, math.floor(.001 * before))
    ceiling = math.floor((1 - saving) * before) - reserve
    feasible = np.flatnonzero((np.arange(len(curve)) >= previous_index) & (curve <= ceiling)
                              & (curve >= math.ceil((1 - saving - tolerance) * before)))
    if not len(feasible):
        raise ValueError('No byte-feasible common MLP/QK/VO progress tuple')
    index = int(feasible[0]); counts = tables['counts'][index]
    result = []; rankings = {}
    for i, layer in enumerate(scores):
        selected = {}
        for j, family in enumerate(FAMILIES):
            old = memberships[i][family]
            values = layer[family]['score'].numpy()
            eligible = np.array([k for k in range(len(values)) if k not in old], dtype=np.int32)
            order = eligible[np.lexsort((eligible, values[eligible]))]
            needed = int(counts[j]) - len(old)
            if needed < 0:
                raise AssertionError('Common-progress mask would shrink')
            selected[family] = old | set(map(int, order[:needed]))
            if len(selected[family]) != int(counts[j]):
                raise AssertionError('Wrong selected family count')
            rankings[f'layer_{i}_{family}_remaining_order'] = order
        result.append(selected)
    return result, dict(progress_index=index, theta=tables['fractions'][index],
                        counts=dict(zip(FAMILIES, map(int, counts))), bytes=int(curve[index]),
                        saving=1 - int(curve[index]) / before, ceiling_bytes=ceiling), rankings
