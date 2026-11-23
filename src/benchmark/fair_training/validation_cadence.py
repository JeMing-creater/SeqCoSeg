"""Validation scheduling helpers for convergence-focused training."""
from __future__ import annotations


def consecutive_nonbest_checks(history):
    """Return the trailing number of validation checks without a raw best."""
    best = None
    stale = 0
    for row in history:
        score = float(row["validation_mean_dice"])
        if best is None or score > best:
            best = score
            stale = 0
        else:
            stale += 1
    return stale


def consecutive_small_gain_checks(history, threshold=0.05):
    """Count trailing checks whose gain over the prior best is below threshold."""
    if threshold <= 0:
        raise ValueError("gain threshold must be positive")
    best = None
    stale = 0
    for row in history:
        score = float(row["validation_mean_dice"])
        if best is None:
            best = score
            stale = 0
            continue
        gain = score - best
        if gain >= threshold:
            stale = 0
        else:
            stale += 1
        if score > best:
            best = score
    return stale


def validation_interval(base_interval, stale_checks, switch_after=2):
    if isinstance(base_interval, bool) or int(base_interval) < 1:
        raise ValueError("base validation interval must be positive")
    if isinstance(stale_checks, bool) or int(stale_checks) < 0:
        raise ValueError("stale validation count must be nonnegative")
    if isinstance(switch_after, bool) or int(switch_after) < 1:
        raise ValueError("switch threshold must be positive")
    return 1 if int(stale_checks) >= int(switch_after) else int(base_interval)


def should_validate(epoch, interval):
    """Use zero-based epoch index and an interval in completed epochs."""
    if isinstance(epoch, bool) or int(epoch) < 0:
        raise ValueError("epoch must be a nonnegative integer")
    if isinstance(interval, bool) or int(interval) < 1:
        raise ValueError("validation interval must be positive")
    return (int(epoch) + 1) % int(interval) == 0


__all__ = ["consecutive_nonbest_checks", "consecutive_small_gain_checks",
           "validation_interval", "should_validate"]
