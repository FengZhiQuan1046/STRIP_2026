"""Discrete local-package allocation with a two-sided exact byte constraint."""
import itertools
import math
import numpy as np

from methods.stripv16.allocation import make_tables
from methods.stripv16.lowbit import FAMILIES


class InfeasibleOptions(ValueError):
    pass


def limits(before, saving, tolerance):
    reserve = min(1048576, math.floor(.001 * before))
    return math.ceil((1-saving-tolerance)*before), math.floor((1-saving)*before)-reserve


def prefix_sizes(width, selected, saving_step, refinement=0):
    """A search grid, not bounds on committed layer/family compression ratios."""
    remaining = width-selected
    if not remaining:
        return [0]
    center = max(1, math.ceil(width*saving_step/.85))
    if refinement == 0:
        values = [0, center, 2*center]
    else:
        values = [0, 1, *range(max(1, center//4), 4*center+1, max(1, center//4))]
    # Include the next selected-column group boundary (also useful for GQA rows).
    boundary = 64 if width > 2048 else 16
    values.append(boundary-selected % boundary)
    return sorted({min(remaining, max(0, k)) for k in values})


def remaining_order(values, old):
    values = values.detach().float().cpu().numpy()
    eligible = np.array([k for k in range(len(values)) if k not in old], dtype=np.int32)
    return eligible[np.lexsort((eligible, values[eligible]))]


def solve_options(groups, fixed, before, saving, tolerance=.005):
    """Exact enumeration for small cases; discrete dual search and swaps otherwise.

    Retain every option for two-sided-band repair, including dominated options.
    Production results explicitly report approximate optimization.
    """
    lower, upper = limits(before, saving, tolerance)
    if lower > upper:
        raise InfeasibleOptions('Header reserve is larger than the allowed storage interval')
    costs = [np.array([o['cost'] for o in group], dtype=np.float64) for group in groups]
    sizes = [np.array([o['bytes'] for o in group], dtype=np.int64) for group in groups]
    if any(not len(c) or not np.isfinite(c).all() for c in costs):
        raise ValueError('Empty or nonfinite package costs')
    def totals(indices):
        return fixed+sum(int(b[k]) for b,k in zip(sizes,indices)), sum(float(c[k]) for c,k in zip(costs,indices))
    best = None
    def consider(indices):
        nonlocal best
        b,c = totals(indices)
        if lower <= b <= upper:
            candidate = (c, -b, tuple(map(int,indices)))
            if best is None or candidate < best:
                best = candidate
    combinations = math.prod(len(g) for g in groups)
    exact = combinations <= 200000
    candidates = []
    if exact:
        for indices in itertools.product(*(range(len(g)) for g in groups)):
            consider(indices)
    else:
        def pick(multiplier):
            indices = tuple(int(np.argmin(c+multiplier*(b-b[0]))) for c,b in zip(costs,sizes))
            candidates.append(indices); consider(indices)
            return totals(indices)[0]
        if pick(0.) > upper:
            high = max((float(c.max()) for c in costs), default=1.) / max(1, before)
            high = max(high, 1e-30)
            for _ in range(100):
                if pick(high) <= upper:
                    break
                high *= 2
            low = 0.
            for _ in range(64):
                mid = (low+high)/2
                if pick(mid) > upper:
                    low = mid
                else:
                    high = mid
        # Repair either side using actual option swaps, never individual scores.
        candidates = list(dict.fromkeys(candidates))
        candidates.sort(key=lambda ks: max(lower-totals(ks)[0], totals(ks)[0]-upper, 0))
        for start in candidates[:8]:
            indices = list(start)
            visited = {tuple(indices)}
            for _ in range(sum(len(g) for g in groups)):
                b,_ = totals(indices)
                if lower <= b <= upper:
                    consider(indices); break
                moves = []
                for i, (cs,bs) in enumerate(zip(costs,sizes)):
                    old = indices[i]
                    for j in range(len(cs)):
                        new_b = b+int(bs[j]-bs[old])
                        if b > upper and not lower <= new_b < b:
                            continue
                        if b < lower and not b < new_b <= upper:
                            continue
                        distance = max(lower-new_b,new_b-upper,0)
                        dc = float(cs[j]-cs[old])
                        moves.append((distance > 0, dc/max(1,abs(new_b-b)), distance, i,j))
                if not moves:
                    break
                moved = False
                for _,_,_,i,j in sorted(moves):
                    trial = indices.copy(); trial[i] = j
                    if tuple(trial) not in visited:
                        indices = trial; visited.add(tuple(indices)); moved=True; break
                if not moved:
                    break
    if best is None:
        raise InfeasibleOptions(f'No nested candidate combination found in byte band [{lower},{upper}]; refine packages')
    _,_,indices = best
    chosen = [g[k] for g,k in zip(groups,indices)]
    b,c = totals(indices)
    return chosen, dict(bytes=b, saving=1-b/before, objective=c, ceiling_bytes=upper,
                        minimum_bytes=lower, solver='exhaustive' if exact else 'discrete_dual_and_exact_byte_swaps',
                        optimal_over_offered_options=exact, option_counts=[len(g) for g in groups])


def selections(groups, masks, fixed, before, saving, tolerance):
    chosen, record = solve_options(groups, fixed, before, saving, tolerance)
    result = [{f:set(old[f]) for f in FAMILIES} for old in masks]
    detail = []
    for option in chosen:
        i = option['layer']
        for family, ids in option['masks'].items():
            result[i][family] = set(ids)
        detail.append({key:value for key,value in option.items() if key != 'masks'})
    record['selected_packages'] = detail
    return result, record
