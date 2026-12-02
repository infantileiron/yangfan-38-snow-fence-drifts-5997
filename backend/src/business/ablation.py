"""Leave-one-transect-out dependence of the candidate split.

For every fitted transect in turn the whole transect is withdrawn, the surface is
rebuilt from the remaining fitted and blind observations with every other measured
point kept, and the candidates are re-classified under the same drift threshold.
The control is the original surface that passed the blind audit.  A candidate
whose class changes when any single fitted transect is missing is not stable; a
candidate is never reported stable unless every fitted transect was withdrawn.
"""

from .priorities import prioritize
from .surface import fit_surface, predict_interval_list

CONTROL = "full"
STABLE = "稳定"
TRANSPECT_SENSITIVE = "随样线改判"
UNDETERMINED = "样线未撤全"
FLIP_SEPARATOR = "; "


class NullStore:
    """Interval source that recomputes everything; persistence is added by the service layer."""

    def __init__(self):
        self.reused = 0
        self.computed = 0

    def intervals(self, observations, candidates, variant, compute):
        self.computed += 1
        return [[float(mean), float(low), float(high)] for mean, low, high in compute()]


def fitted_transects(training):
    return sorted({row["transect"] for row in training})


def without_transect(training, name):
    return [row for row in training if row["transect"] != name]


def variant_label(name):
    return f"without:{name}"


def classify(candidates, intervals, parameter):
    return [prioritize(row, interval, parameter) for row, interval in zip(candidates, intervals)]


def surface_intervals(store, training, holdout, candidates):
    """Intervals of the control surface and of every leave-one-transect-out surface.

    Each entry carries the withdrawn transect (``None`` for the control) and the
    cache variant it was stored under.  ``store`` is consulted before any refit, so
    an interrupted run resumes without recomputing variants already produced.
    Variants are committed one at a time, so whatever finished before an
    interruption is already durable.
    """
    observations = training + holdout
    yield {
        "transect": None,
        "variant": CONTROL,
        "intervals": store.intervals(
            observations, candidates, CONTROL,
            lambda: predict_interval_list(fit_surface(observations), candidates),
        ),
    }
    for name in fitted_transects(training):
        kept = without_transect(training, name)
        remaining = kept + holdout
        try:
            intervals = store.intervals(
                remaining, candidates, variant_label(name),
                lambda remaining=remaining: predict_interval_list(fit_surface(remaining), candidates),
            )
        except Exception as exc:  # a removal that cannot be rebuilt must not be counted
            yield {"transect": name, "variant": variant_label(name), "intervals": None, "error": str(exc)}
            continue
        yield {"transect": name, "variant": variant_label(name), "intervals": intervals}


def dependence(candidates, control, removed, parameter):
    """List ``(transect, new decision)`` for every withdrawal that changes a candidate's class."""
    changes = {row["sample_id"]: [] for row in candidates}
    baseline = {row["sample_id"]: row["decision"] for row in control}
    for name, intervals in removed:
        for row in classify(candidates, intervals, parameter):
            if row["decision"] != baseline[row["sample_id"]]:
                changes[row["sample_id"]].append((name, row["decision"]))
    return changes


def annotate(rows, changes, audited, evaluated):
    """Record which withdrawal flips a candidate and whether the sweep was complete.

    ``audited`` is every fitted transect and ``evaluated`` the ones whose rebuilt
    surface was actually classified.  Missing even one withdrawal means no
    candidate in this pass may be reported as stable.
    """
    complete = set(audited) <= set(evaluated)
    for row in rows:
        flips = changes[row["sample_id"]]
        row["ablation"] = [{"transect": name, "decision": decision} for name, decision in flips]
        row["ablation_flips"] = FLIP_SEPARATOR.join(f"{name}→{decision}" for name, decision in flips)
        if flips:
            row["stability"] = TRANSPECT_SENSITIVE
        else:
            row["stability"] = STABLE if complete else UNDETERMINED
    return rows


def unstable(rows):
    return [row["sample_id"] for row in rows if row["stability"] == TRANSPECT_SENSITIVE]


def undetermined(rows):
    return [row["sample_id"] for row in rows if row["stability"] == UNDETERMINED]
