"""Offline, exact-value metrics for causal current-fact diagnostics.

These functions consume evaluator truth only after writes. Undefined conditional
rates are ``None``; their integer counts remain available for later aggregation.
"""

from collections.abc import Mapping


GROUPS = ("new", "update", "keep")
COUNT_FIELDS = ("query_correct", "query_total", "query_answered", "missing_predictions",
                "old_value_errors", "old_value_total")


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _empty_counts():
    return {**dict.fromkeys(COUNT_FIELDS, 0),
            "groups": {group: {"correct": 0, "total": 0} for group in GROUPS}}


def _add_rates(result):
    result["query_accuracy"] = _rate(result["query_correct"], result["query_total"])
    result["coverage"] = _rate(result["query_answered"], result["query_total"])
    result["old_value_error_rate"] = _rate(result["old_value_errors"], result["old_value_total"])
    for counts in result["groups"].values():
        counts["accuracy"] = _rate(counts["correct"], counts["total"])
    return result


def _nonnegative_integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _string(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def score_episode(queries, predictions, expected_group_counts=None):
    """Score all queries, retaining omitted predictions as incorrect abstentions.

    ``predictions`` maps query IDs to exact strings or ``None``. Extra IDs and
    duplicate query IDs are errors. Each query has ``query_id``, ``group`` and
    ``answer``; optional ``old_values`` supplies observed superseded values.
    Old-value error rate uses all update queries as its denominator. No text
    normalization or candidate-answer lookup is performed.
    """
    if not isinstance(predictions, Mapping):
        raise ValueError("predictions must be a query-id mapping")
    records, query_ids = [], set()
    for query in queries:
        if not isinstance(query, Mapping):
            raise ValueError("each query must be a mapping")
        try:
            query_id = _string(query["query_id"], "query_id")
            group = query["group"]
            answer = _string(query["answer"], "answer")
        except KeyError as error:
            raise ValueError(f"query missing {error.args[0]}") from error
        if query_id in query_ids:
            raise ValueError(f"duplicate query_id: {query_id}")
        if group not in GROUPS:
            raise ValueError(f"unsupported query group: {group}")
        old_values = query.get("old_values", [])
        if not isinstance(old_values, (list, tuple)):
            raise ValueError("old_values must be a list or tuple of strings")
        if any(not isinstance(value, str) or not value or value == answer for value in old_values):
            raise ValueError("old_values must contain superseded nonempty strings")
        query_ids.add(query_id)
        records.append((query_id, group, answer, old_values))
    if set(predictions) - query_ids:
        raise ValueError("predictions contain unasked query IDs")
    if any(value is not None and not isinstance(value, str) for value in predictions.values()):
        raise ValueError("predictions must contain exact strings or None")

    result = _empty_counts()
    for query_id, group, answer, old_values in records:
        prediction = predictions.get(query_id)
        correct = prediction == answer
        result["query_total"] += 1
        result["query_correct"] += int(correct)
        result["query_answered"] += int(prediction is not None)
        result["missing_predictions"] += int(query_id not in predictions)
        result["groups"][group]["total"] += 1
        result["groups"][group]["correct"] += int(correct)
        if group == "update":
            result["old_value_total"] += 1
            result["old_value_errors"] += int(not correct and prediction in old_values)
    if expected_group_counts is not None:
        if not isinstance(expected_group_counts, Mapping) or set(expected_group_counts) != set(GROUPS):
            raise ValueError("expected_group_counts must contain exactly new/update/keep")
        for group in GROUPS:
            expected = _nonnegative_integer(expected_group_counts[group], f"expected_group_counts.{group}")
            if result["groups"][group]["total"] != expected:
                raise ValueError(f"query count differs from expected for {group}")
    result["episode_joint_correct"] = bool(result["query_total"] and result["query_correct"] == result["query_total"])
    return _add_rates(result)


def _validate_episode_counts(score):
    if not isinstance(score, Mapping):
        raise ValueError("episode score must be a mapping")
    try:
        for field in COUNT_FIELDS:
            _nonnegative_integer(score[field], field)
        if set(score["groups"]) != set(GROUPS):
            raise ValueError("episode score must contain all three query groups")
        for group in GROUPS:
            counts = score["groups"][group]
            for field in ("correct", "total"):
                _nonnegative_integer(counts[field], f"groups.{group}.{field}")
            if counts["correct"] > counts["total"]:
                raise ValueError("group correct count exceeds its denominator")
        if sum(score["groups"][group]["total"] for group in GROUPS) != score["query_total"]:
            raise ValueError("group totals differ from query total")
        if sum(score["groups"][group]["correct"] for group in GROUPS) != score["query_correct"]:
            raise ValueError("group correct counts differ from query correct")
        if not score["query_correct"] <= score["query_answered"] <= score["query_total"]:
            raise ValueError("invalid answered/correct counts")
        if score["missing_predictions"] + score["query_answered"] > score["query_total"]:
            raise ValueError("missing and answered counts exceed query total")
        update = score["groups"]["update"]
        if score["old_value_total"] != update["total"] or score["old_value_errors"] > update["total"] - update["correct"]:
            raise ValueError("invalid old-value counts")
        joint = bool(score["query_total"] and score["query_correct"] == score["query_total"])
        if type(score["episode_joint_correct"]) is not bool or score["episode_joint_correct"] != joint:
            raise ValueError("episode joint success conflicts with exact query counts")
    except (KeyError, TypeError) as error:
        raise ValueError("malformed episode counts") from error


def aggregate_episodes(scores):
    """Pool counts while computing JointAcc over whole, equally sized episodes.

    Different per-group cardinalities must be stratified by the caller before
    aggregation. Input rates are recomputed from integer counts, never averaged.
    """
    result = _empty_counts()
    result.update(episodes=0, joint_correct=0)
    expected_counts = None
    for score in scores:
        _validate_episode_counts(score)
        counts = tuple(score["groups"][group]["total"] for group in GROUPS)
        if expected_counts is None:
            expected_counts = counts
        elif counts != expected_counts:
            raise ValueError("episode group counts differ; aggregate each stratum separately")
        result["episodes"] += 1
        result["joint_correct"] += int(score["episode_joint_correct"])
        for field in COUNT_FIELDS:
            result[field] += score[field]
        for group in GROUPS:
            for field in ("correct", "total"):
                result["groups"][group][field] += score["groups"][group][field]
    result["joint_accuracy"] = _rate(result["joint_correct"], result["episodes"])
    return _add_rates(result)


def score_non_target_break(before, after, truth, target_entity, shared_before_correct=None):
    """Measure incorrect/absent after-reads among previously correct non-targets.

    ``truth`` is the before-checkpoint current truth; every non-target value must
    remain unchanged across this single revision. The target is excluded even
    when present in all maps. A paired common-correct set must be a subset of
    this method's before-correct non-target entities; an empty set stays undefined.
    Missing reads and explicit ``None`` are both incorrect.
    """
    if not all(isinstance(mapping, Mapping) for mapping in (before, after, truth)):
        raise ValueError("before/after/truth must be entity mappings")
    _string(target_entity, "target_entity")
    if target_entity not in truth:
        raise ValueError("target_entity must exist in before truth")
    for entity, value in truth.items():
        _string(entity, "truth entity")
        _string(value, "truth value")
    for mapping in (before, after):
        if set(mapping) - set(truth):
            raise ValueError("reads contain entities absent from before truth")
        if any(value is not None and not isinstance(value, str) for value in mapping.values()):
            raise ValueError("reads must contain exact strings or None")
    correct = {entity for entity, value in truth.items()
               if entity != target_entity and before.get(entity) == value}
    broken = {entity for entity in correct if after.get(entity) != truth[entity]}
    result = {"before_correct": len(correct), "broken": len(broken),
              "break_rate": _rate(len(broken), len(correct)),
              "shared_before_correct": None, "shared_broken": None, "shared_break_rate": None}
    if shared_before_correct is not None:
        if isinstance(shared_before_correct, (str, bytes, Mapping)):
            raise ValueError("shared_before_correct must be an entity collection")
        try:
            shared = set(shared_before_correct)
        except TypeError as error:
            raise ValueError("shared_before_correct must be an entity collection") from error
        if not shared <= correct:
            raise ValueError("shared_before_correct is not a subset of before-correct non-targets")
        shared_broken = len(shared & broken)
        result.update(shared_before_correct=len(shared), shared_broken=shared_broken,
                      shared_break_rate=_rate(shared_broken, len(shared)))
    return result
