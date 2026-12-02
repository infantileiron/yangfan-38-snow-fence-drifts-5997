"""Content-addressed store for candidate prediction intervals.

Intervals depend only on the measured readings, the candidate coordinates and the
surface variant (the control surface or one with a fitted transect withdrawn).
They do not depend on the drift threshold, so every threshold tried against the
same observation batch reuses the same rows.  The key is a digest of the content,
therefore editing a reading or a candidate coordinate produces a new key and the
stale intervals are never served again.
"""

import hashlib
import json

from sqlalchemy.exc import IntegrityError

from src.config.settings import Session
from src.models.prediction import PredictionCache

# Bump when the kernel, noise level or interval multiplier changes so intervals
# produced by an older surface definition are not reused.
MODEL_VERSION = "matern32-19-11-noise0.008-1.96"


def observation_signature(rows):
    """Measured points that determine a surface: coordinates and readings."""
    return sorted(
        [
            row["survey_round"],
            row["transect"],
            float(row["along_fence_m"]),
            float(row["downwind_m"]),
            float(row["depth_cm"]),
        ]
        for row in rows
    )


def candidate_signature(rows):
    """Candidate coordinates, in prediction order, that determine where intervals are wanted."""
    return [
        [row["sample_id"], float(row["along_fence_m"]), float(row["downwind_m"])]
        for row in rows
    ]


def fingerprint(observations, candidates, variant):
    payload = json.dumps(
        {
            "model": MODEL_VERSION,
            "observations": observation_signature(observations),
            "candidates": candidate_signature(candidates),
            "variant": variant,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _normalise(intervals):
    return [[float(mean), float(low), float(high)] for mean, low, high in intervals]


class PredictionStore:
    """Persist each surface variant's intervals so an interrupted run can resume.

    A variant already stored is never refitted, so both thresholds of a batch and
    any retry after an interruption share the intervals produced once.
    """

    def __init__(self):
        self.reused = 0
        self.computed = 0

    def intervals(self, observations, candidates, variant, compute):
        key = fingerprint(observations, candidates, variant)
        with Session() as db:
            item = db.get(PredictionCache, key)
            if item is not None:
                self.reused += 1
                return _normalise(item.intervals)
        values = _normalise(compute())
        # Commit each variant on its own: an interrupted run keeps what it finished,
        # and a resumed run only refits the variants that are still missing.
        with Session.begin() as db:
            try:
                with db.begin_nested():
                    db.add(PredictionCache(key=key, variant=variant, intervals=values))
                    db.flush()
            except IntegrityError:
                # A concurrent run stored the identical variant first; both are equal.
                self.reused += 1
                return values
        self.computed += 1
        return values
