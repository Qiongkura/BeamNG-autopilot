"""Candidate trajectory hysteresis: stop the planner flapping between paths.

The layered planner re-scores its whole candidate fan every tick, so two
candidates whose costs are within noise of each other win on alternate
frames.  The car then follows a different trajectory every 0.5 s - the
"steering intent changes every tick" behaviour the improvement plan
(phase D1) asks to remove - even though both candidates are safe.

Hysteresis fixes the *decision*, never the safety: a candidate may only
be kept while the constraint scorer still accepts it THIS tick, and every
keep/switch decision is recorded for telemetry
(``candidate_switch_count`` / ``candidate_switch_reason`` /
``current_candidate_age``).

Switch rules (first match wins), with ``feasible`` sorted by cost:

1. no previous choice                 -> switch ``first_choice``
2. the previous candidate is no
   longer feasible this tick           -> switch ``previous_infeasible``
   (it disappeared or the scorer declined it: an immediate hazard or a
   genuinely unusable path, never held)
3. ``emergency`` (caller-declared
   immediate collision risk)           -> switch ``emergency``
4. dwell time not yet served          -> hold   ``min_dwell``
5. the previous candidate's own cost
   exploded vs. when it was chosen     -> switch ``previous_degraded``
6. a new candidate beats it by more
   than ``cost_margin``                -> switch ``cost_improved``
7. otherwise                          -> hold   ``cost_margin``

Pure logic: it takes the per-tick feasible list and returns which entry
to drive.  It never builds a path and never relaxes a constraint.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Minimum time a chosen candidate is kept before cost alone may replace
# it (plan's suggested 0.5-1.0 s band; the control loop is ~2 Hz).
HYSTERESIS_MIN_DWELL_S = 0.7
# How much cheaper a new candidate must be: absolute cost units.  The
# selector's costs are weighted sums (collision weight 5.0), so this is
# well below one collision-penalty step but above per-tick jitter.
HYSTERESIS_COST_MARGIN = 0.6
# The kept candidate's own cost growing by this factor (plus the margin)
# counts as degradation: it is still feasible, but it got much worse.
HYSTERESIS_DEGRADE_RATIO = 1.5

REASON_FIRST = "first_choice"
REASON_GONE = "previous_infeasible"
REASON_EMERGENCY = "emergency"
REASON_DWELL = "min_dwell"
REASON_DWELL_ESCAPE = "dwell_extreme_deviation"
REASON_DEGRADED = "previous_degraded"
REASON_IMPROVED = "cost_improved"
REASON_MARGIN = "cost_margin"

_SWITCH_REASONS = (REASON_FIRST, REASON_GONE, REASON_EMERGENCY,
                   REASON_DWELL_ESCAPE, REASON_DEGRADED, REASON_IMPROVED)

# A ``min_dwell`` hold exists to stop the planner flapping between
# near-equal candidates - never to pin one that is metrically far from
# the lane the constraints just approved.  Stage 31 live run r2 frame 18
# held a candidate whose lane deviation was 2.86 m (best bearing 56
# degrees off the lane bearing) for a full dwell tick while SIX better
# candidates were already feasible; the car kept accelerating along it and
# left the lane.  A hold is abandoned when BOTH of these hold:
#
#   * the held candidate's lane deviation is at least
#     HYSTERESIS_ESCAPE_MIN_DEV_M, and
#   * the best admissible candidate is better by at least
#     HYSTERESIS_ESCAPE_IMPROVE_M.
#
# The deviation bar is well outside normal intra-lane motion (a healthy
# reference reads |ref_lat| <= 0.25 m), and the improvement bar is larger
# than the ordinary cost margin so a merely-tidy alternative cannot
# override the dwell.
HYSTERESIS_ESCAPE_MIN_DEV_M = 1.5
HYSTERESIS_ESCAPE_IMPROVE_M = 0.5


def candidate_key(candidate) -> tuple:
    """Stable identity of a candidate across ticks.

    The fan is rebuilt every tick, so identity must come from the
    generator's parameters, not from the path array: arcs are keyed by
    curvature, lane shifts by their offset, everything else by kind.
    """
    meta = getattr(candidate, "meta", None) or {}
    kind = str(meta.get("kind", "?"))
    for field_name in ("steer", "offset"):
        if field_name in meta:
            try:
                return (kind, round(float(meta[field_name]), 4))
            except (TypeError, ValueError):
                return (kind,)
    return (kind,)


@dataclass
class HysteresisState:
    """Bookkeeping for the current choice (telemetry + decisions)."""

    key: tuple | None = None
    cost: float = float("inf")
    chosen_at: float | None = None
    switches: int = 0
    last_reason: str = ""
    last_switch_at: float | None = None
    holds: int = 0
    last_switch_age_s: float | None = None

    def digest(self, now_s: float | None = None) -> dict:
        age = None
        if self.chosen_at is not None and now_s is not None:
            age = max(0.0, float(now_s) - float(self.chosen_at))
        return {
            "kind": (self.key[0] if self.key else None),
            "key": (None if self.key is None
                    else [str(self.key[0]),
                          (None if len(self.key) < 2 else self.key[1])]),
            "switch": int(self.last_reason in _SWITCH_REASONS),
            "reason": self.last_reason,
            "age_s": (None if age is None else round(float(age), 2)),
            "n_switch": int(self.switches),
            "n_hold": int(self.holds),
            "last_switch_age_s": (
                None if self.last_switch_age_s is None
                else round(float(self.last_switch_age_s), 2)),
        }


def _lane_dev(candidate) -> float | None:
    """Metres this candidate sits from the lane centre, if it was scored.

    ``Constraints.score`` writes ``lane_dev_m`` while it evaluates a
    candidate; a candidate built outside that path (a hold path, a unit
    test stub) has no such key and must be treated as "unknown", never as
    "well centred".
    """
    meta = getattr(candidate, "meta", None)
    if not isinstance(meta, dict):
        return None
    value = meta.get("lane_dev_m")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _decide(prev, entries, best_cost: float, now_s: float,
            min_dwell_s: float, cost_margin: float, degrade_ratio: float,
            state) -> tuple[str, tuple | None]:
    """Which rule wins this tick, and the entry it selects (if not ``prev``).

    Split out of :meth:`CandidateHysteresis.choose` so the rule ladder is
    one readable list instead of being tangled with the state update.
    ``prev`` is ``None`` when the previously chosen candidate is no longer
    admissible.  The second return value is only meaningful for
    ``REASON_DWELL_ESCAPE``.
    """
    if state.key is None:
        return REASON_FIRST, None
    if prev is None:
        return REASON_GONE, None
    holding = (state.chosen_at is not None
               and now_s - state.chosen_at < min_dwell_s)
    if holding:
        # A dwell hold is a decision rule, not a safety rule: it may not
        # pin a candidate that sits metres from the lane when a much
        # better-centred one is already admissible THIS tick (U-31-4).
        escaped, entry = _dwell_escape(prev[1], entries)
        return (REASON_DWELL_ESCAPE if escaped else REASON_DWELL), entry
    if float(prev[0]) > state.cost * degrade_ratio + cost_margin:
        return REASON_DEGRADED, None
    if float(best_cost) < float(prev[0]) - cost_margin:
        return REASON_IMPROVED, None
    return REASON_MARGIN, None


def _dwell_escape(prev, entries) -> tuple[bool, object | None]:
    """Whether a ``min_dwell`` hold should be abandoned, and for which entry.

    See ``HYSTERESIS_ESCAPE_MIN_DEV_M``: a hold may only stand while the
    candidate it protects is roughly where the lane says the car belongs.
    Both the deviation and the improvement must clear their bars, and an
    unknown deviation never escapes (it is not evidence of a bad hold).

    The replacement is the admissible entry CLOSEST to the lane centre,
    not merely the cheapest one: cost already weights collision and
    progress, so the cheapest path can still be the one sitting furthest
    from the lane - which is the whole failure this rule exists for.  The
    chosen entry keeps its own cost, so the planner still drives the path
    it evaluated.
    """
    prev_dev = _lane_dev(prev)
    if prev_dev is None or prev_dev < HYSTERESIS_ESCAPE_MIN_DEV_M:
        return False, None
    best_entry = None
    best_dev = prev_dev - HYSTERESIS_ESCAPE_IMPROVE_M
    for cost, cand in entries:
        if candidate_key(cand) == candidate_key(prev):
            continue
        dev = _lane_dev(cand)
        if dev is None or dev > best_dev:
            continue
        best_dev = dev
        best_entry = (float(cost), cand)
    if best_entry is None:
        return False, None
    return True, best_entry


@dataclass
class CandidateHysteresis:
    """Keep the current candidate unless a rule says otherwise."""

    min_dwell_s: float = HYSTERESIS_MIN_DWELL_S
    cost_margin: float = HYSTERESIS_COST_MARGIN
    degrade_ratio: float = HYSTERESIS_DEGRADE_RATIO
    state: HysteresisState = field(default_factory=HysteresisState)

    def choose(self, feasible, now_s: float, *,
               emergency: bool = False):
        """Pick one entry from ``feasible`` (``[(cost, candidate), ...]``).

        ``feasible`` must already be this tick's constraint-approved
        list, sorted ascending by cost.  Returns ``(cost, candidate,
        info)`` where ``info`` describes the decision for telemetry.
        """
        entries = list(feasible or ())
        if not entries:
            return None
        best_cost, best = entries[0]
        prev = None
        if self.state.key is not None:
            for cost, cand in entries:
                if candidate_key(cand) == self.state.key:
                    prev = (float(cost), cand)
                    break

        reason, escape = _decide(prev, entries, best_cost, now_s,
                                 self.min_dwell_s, self.cost_margin,
                                 self.degrade_ratio, self.state)
        if emergency and reason not in (REASON_FIRST, REASON_GONE):
            # A caller-declared immediate hazard outranks every hold.
            reason, escape = REASON_EMERGENCY, None

        if reason in _SWITCH_REASONS:
            if reason == REASON_DWELL_ESCAPE and escape is not None:
                cost, cand = escape
            else:
                cost, cand = float(best_cost), best
            if self.state.chosen_at is not None:
                self.state.last_switch_age_s = max(
                    0.0, float(now_s) - float(self.state.chosen_at))
            self.state.key = candidate_key(cand)
            self.state.cost = cost
            self.state.chosen_at = float(now_s)
            self.state.switches += 1
            self.state.last_switch_at = float(now_s)
        else:
            cost, cand = float(prev[0]), prev[1]
            # refresh the recorded cost so "previous_degraded" measures
            # growth against the last accepted value, not the first one
            self.state.cost = cost
            self.state.holds += 1
        self.state.last_reason = reason
        return cost, cand, self.state.digest(now_s)

    def reset(self) -> None:
        self.state = HysteresisState()
