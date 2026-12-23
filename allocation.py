# allocation.py
"""Screen-time allocation: how many seconds each timeline entry gets.

Pure functions (no MoviePy) so the duration math is unit-testable:

  overflow_keep()    drop the lowest-weight entries when even the per-clip
                     floor can't fit the target
  allocate()         weighted waterfill with staged ceiling relaxation and a
                     fixed point over transition overlap, landing the planned
                     total exactly on target + overlap (footage permitting)
  modulate_pacing()  zero-sum rhythm/energy modulation of the allocation
"""

from typing import List, Sequence, Tuple

FLOOR = 1.5


def overflow_keep(weights: Sequence[float], desired_total: float, floor: float = FLOOR) -> List[int]:
    """Indices to keep (original order) so that n·floor fits the target (+5%)."""
    keep = list(range(len(weights)))
    while len(keep) > 1 and len(keep) * floor > desired_total * 1.05:
        drop = min(keep, key=lambda i: weights[i])
        keep.remove(drop)
    return keep


def expected_overlap(allocs: Sequence[float], pair_ideal: Sequence[float]) -> float:
    """Timeline consumed by transitions: each pair overlaps
    min(ideal, 20% of the shorter clip), or 0 when that's under 0.12 s or the
    pair is a hard cut (ideal 0)."""
    total = 0.0
    prev_d = allocs[0] if allocs else 0.0
    for i in range(1, len(allocs)):
        ideal = pair_ideal[i - 1] if i - 1 < len(pair_ideal) else 0.0
        safe = min(ideal, 0.20 * min(prev_d, allocs[i]))
        tdur = safe if safe >= 0.12 else 0.0
        total += tdur
        prev_d = allocs[i] - tdur
    return total


def _waterfill(weights: Sequence[float], budget: float, ceilings: Sequence[float],
               floor: float) -> List[float]:
    n = len(weights)
    alloc = [0.0] * n
    fixed = [False] * n
    rem = budget
    for _ in range(n + 2):
        free = [i for i in range(n) if not fixed[i]]
        if not free:
            break
        wsum = sum(weights[i] for i in free) or 1e-9
        pinned = False
        for i in free:
            t = rem * weights[i] / wsum
            if t >= ceilings[i] - 1e-6:
                alloc[i], fixed[i] = ceilings[i], True
                rem -= ceilings[i]
                pinned = True
            elif t <= floor + 1e-6:
                alloc[i], fixed[i] = floor, True
                rem -= floor
                pinned = True
        if not pinned:
            wsum = sum(weights[i] for i in free) or 1e-9
            for i in free:
                alloc[i] = rem * weights[i] / wsum
            break
    return alloc


def allocate(
    weights: Sequence[float],
    clip_durs: Sequence[float],
    desired_total: float,
    pair_ideal: Sequence[float],
    trim_mult: float,
    floor: float = FLOOR,
) -> Tuple[List[float], List[float], float]:
    """Returns (allocations, ceilings, expected_overlap).

    Ceiling stages, relaxed only as far as needed to fill the budget:
      0 footage ∧ monopoly cap ∧ tone cap
      1 tone cap scaled up by the deficit ratio
      2 footage ∧ monopoly cap
      3 footage only
    """
    n = len(weights)
    if n == 0:
        return [], [], 0.0
    ceil_ratio = max(0.45, 1.0 / max(1, n))
    tone_ceil = max((desired_total / n) * trim_mult, (desired_total / n) * 0.50)

    def _ceilings_for(stage: int, budget: float) -> List[float]:
        if stage == 0:
            caps = [min(clip_durs[i], desired_total * ceil_ratio, tone_ceil) for i in range(n)]
        elif stage == 1:
            base = [min(clip_durs[i], desired_total * ceil_ratio, tone_ceil) for i in range(n)]
            ratio = (budget / max(sum(max(floor, c) for c in base), 1e-6)) * 1.05
            caps = [min(clip_durs[i], desired_total * ceil_ratio, tone_ceil * max(1.0, ratio))
                    for i in range(n)]
        elif stage == 2:
            caps = [min(clip_durs[i], desired_total * ceil_ratio) for i in range(n)]
        else:
            caps = list(clip_durs)
        return [max(floor, c) for c in caps]

    overlap = 0.0
    alloc = [floor] * n
    ceilings = _ceilings_for(3, desired_total)
    for _ in range(4):
        budget = max(desired_total + overlap, n * floor)
        for stage in range(4):
            ceilings = _ceilings_for(stage, budget)
            if sum(ceilings) >= budget - 0.01 or stage == 3:
                break
        alloc = _waterfill(weights, budget, ceilings, floor)
        new_overlap = expected_overlap(alloc, pair_ideal)
        if abs(new_overlap - overlap) < 0.05:
            overlap = new_overlap
            break
        overlap = new_overlap
    return alloc, ceilings, overlap


def modulate_pacing(alloc: Sequence[float], ceilings: Sequence[float],
                    mults: Sequence[float], floor: float = FLOOR) -> List[float]:
    """Scale each allocation by its multiplier, then redistribute the residual
    among entries with head-room so the total is exactly preserved."""
    n = len(alloc)
    if n <= 1:
        return list(alloc)
    pre_total = sum(alloc)
    mod = [min(ceilings[i], max(floor, alloc[i] * mults[i])) for i in range(n)]
    residual = pre_total - sum(mod)
    for _ in range(3):
        if abs(residual) < 0.01:
            break
        room = [(ceilings[i] - mod[i]) if residual > 0 else (mod[i] - floor) for i in range(n)]
        total_room = sum(r for r in room if r > 0)
        if total_room <= 1e-6:
            break
        for i in range(n):
            if room[i] > 0:
                mod[i] = min(ceilings[i], max(floor, mod[i] + residual * (room[i] / total_room)))
        residual = pre_total - sum(mod)
    return mod
