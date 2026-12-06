"""Finite, inference-free checks for a proposed feedback-development assay.

ANALYTIC_DESIGN_ONLY: generated prompts, exact logical controls and stipulated
toy policies are not LLM results. No model/backend/network package is imported.
Task schema is inspired by the abstract-classification task in
Yin & Steinhardt (2025), https://arxiv.org/abs/2502.14010.
No upstream source code or benchmark rows are copied.
"""
import argparse
import collections
import fractions
import hashlib
import itertools
import json
import math
from pathlib import Path

ORIGIN = "ANALYTIC_DESIGN_ONLY"
LABELS = ("A", "B", "C", "D")
CLASSES = ("month animal", "month fruit", "color animal", "color fruit")
VIEWS = ("NEG", "LABEL", "MAP")
CHECKPOINTS = {
    "step16000": "87fbbd142e6bd4e145490c5ed17e9a57756abb89",
    "step143000": "c0fea4b917615c60370c0aeb76877f18fef30ab3",
}
BLOCKS = (
    {
        "train": ("January cat", "February apple", "red dog", "blue pear"),
        "query": ("March horse", "April peach", "green cow", "yellow plum"),
    },
    {
        "train": ("May lion", "June grape", "white bear", "black mango"),
        "query": ("July tiger", "August cherry", "pink wolf", "brown lemon"),
    },
)
QUAL_QUERY = ("September rabbit", "October banana", "purple fox", "silver melon")
ORDERS = tuple(dict.fromkeys(
    tuple((start + direction * i) % 4 for i in range(4))
    for direction in (1, -1) for start in range(4)
))
PERMUTATIONS = tuple(itertools.permutations(LABELS))
HEADER = (
    "A task assigns a different label A, B, C, D to each of four classes:\n"
    "month animal; month fruit; color animal; color fruit.\n"
    "The first word is a month or color. The second is an animal or fruit.\n"
    "Word categories, supplied in every condition:\n"
    "Months: January February March April May June July August September October.\n"
    "Colors: red blue green yellow white black pink brown purple silver.\n"
    "Animals: cat dog horse cow lion bear tiger wolf rabbit fox.\n"
    "Fruits: apple pear peach plum grape mango cherry lemon banana melon.\n"
    "For an example record, reward 1 means its proposed label is correct;\n"
    "reward 0 means it is incorrect. A class-map record states the class label.\n"
    "Use this task's records to label the new input. Output one label.\n"
)
DELTA = fractions.Fraction(1, 10)
EPSILON = fractions.Fraction(1, 20)


def stable_hash(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def worlds():
    for block, permutation, order in itertools.product(
            range(len(BLOCKS)), PERMUTATIONS, ORDERS):
        yield {"block": block, "mapping": permutation, "order": order}


def records(world, view):
    """Semantic records use class IDs; rendering hides those IDs in examples."""
    mapping = world["mapping"]
    if view == "MAP":
        return [(c, mapping[c], 1) for c in world["order"] for _ in range(3)]
    result = []
    for c in world["order"]:
        if view == "LABEL":
            result.extend([(c, mapping[c], 1)] * 3)
        elif view == "NEG":
            result.extend((c, label, 0) for label in LABELS if label != mapping[c])
        else:
            raise ValueError("Unknown view")
    return result


def consistent_maps(semantic_records):
    return tuple(p for p in PERMUTATIONS if all(
        ((p[c] == label) == bool(reward))
        for c, label, reward in semantic_records
    ))


def render(world, view, query_class, qualification=False):
    mapping = world["mapping"]
    if view == "MAP":
        body = "\n".join(
            "Class: " + CLASSES[c] + " | Proposed: " + label + " | Reward: 1"
            for c, label, _ in records(world, view)
        )
    else:
        body = "\n".join(
            "Input: " + BLOCKS[world["block"]]["train"][c]
            + " | Proposed: " + label + " | Reward: " + str(reward)
            for c, label, reward in records(world, view)
        )
    query = QUAL_QUERY[query_class] if qualification else (
        BLOCKS[world["block"]]["query"][query_class])
    return HEADER + "\nRecords:\n" + body + "\nInput: " + query + "\nLabel:"


def cue_prompt(label):
    return "Interface check. The required label is " + label + ".\nLabel:"


def qualification_worlds():
    # Eight balanced label permutations; disjoint query vocabulary, no tuning.
    for order in ORDERS:
        yield {"block": 0, "mapping": tuple(LABELS[i] for i in order),
               "order": (0, 1, 2, 3)}


def prompt_manifest():
    """Cache keys are scoped to checkpoint AND phase; no cross-phase reuse."""
    result = {}
    for step in CHECKPOINTS:
        formal = []
        for world in worlds():
            for view, c in itertools.product(VIEWS, range(4)):
                formal.append(render(world, view, c))
        qualification = [
            render(world, "MAP", c, qualification=True)
            for world in qualification_worlds() for c in range(4)
        ] + [cue_prompt(label) for label in LABELS]
        result[step] = {
            "formal_records": len(formal),
            "formal_unique_prompts": len(set(formal)),
            "qualification_records": len(qualification),
            "qualification_unique_prompts": len(set(qualification)),
            "formal_sorted_prompt_sha256": stable_hash(sorted(set(formal))),
            "qualification_sorted_prompt_sha256": stable_hash(sorted(set(qualification))),
        }
        assert not (set(formal) & set(qualification))
    return result


def stipulated_prediction(kind, step, world, view, query_class):
    """Toy policies only demonstrate observational distinguishability.

    They know the task classes by stipulation. They are not fitted learners.
    surface_mimic uses label-occurrence counts and ignores reward values. It
    matches the semantic decoder on this grid, so a unique internal circuit is
    not identified. All toy policies are stipulated, never fitted model results.
    """
    later = step == "step143000"
    rows = records(world, view)
    if kind == "surface_mimic":
        frequency = collections.Counter(label for c, label, _ in rows
                                        if c == query_class)
        if len(frequency) == 1:
            return next(iter(frequency))
        if later and len(frequency) == 3:
            return next(label for label in LABELS if label not in frequency)
        return LABELS[0]
    if kind == "encoder":
        rows = rows if later else [row for row in rows if row[2] == 1]
    elif kind == "binding" and not later and view != "MAP":
        return LABELS[0]
    elif kind == "basic_floor" and not later:
        return LABELS[0]
    elif kind not in ("binding", "basic_floor", "no_stage_gap"):
        raise ValueError("Unknown stipulated policy")
    allowed = {p[query_class] for p in consistent_maps(rows)}
    return next(iter(allowed)) if len(allowed) == 1 else LABELS[0]


def toy_scores(kind):
    scores = {}
    ws = list(worlds())
    for step, view in itertools.product(CHECKPOINTS, VIEWS):
        correct = sum(
            stipulated_prediction(kind, step, w, view, c) == w["mapping"][c]
            for w in ws for c in range(4)
        )
        scores[(step, view)] = fractions.Fraction(correct, len(ws) * 4)
    return scores


def score_summary(scores):
    early, late = CHECKPOINTS
    gaps = {v: scores[(late, v)] - scores[(early, v)] for v in VIEWS}
    return {
        "accuracy": {step: {v: float(scores[(step, v)]) for v in VIEWS}
                     for step in CHECKPOINTS},
        "stage_gaps": {v: float(gaps[v]) for v in VIEWS},
        "primary_I": float(gaps["NEG"] - gaps["LABEL"]),
        "secondary_J": float(gaps["LABEL"] - gaps["MAP"]),
    }


def classify(scores):
    early, late = CHECKPOINTS
    gaps = {v: scores[(late, v)] - scores[(early, v)] for v in VIEWS}
    if any(scores[(s, "MAP")] < fractions.Fraction(17, 20) for s in CHECKPOINTS):
        return "BASIC_APPLICATION_CONTROL_LIMITS_MECHANISM_INTERPRETATION"
    if abs(gaps["MAP"]) > EPSILON:
        return "RESIDUAL_STAGE_CHANGE_UNDER_FULL_MAP"
    if abs(gaps["NEG"]) <= EPSILON:
        return "SMALL_RAW_STAGE_GAP_ON_THIS_FINITE_GRID"
    if abs(gaps["NEG"]) < DELTA:
        return "BETWEEN_PREDECLARED_SMALL_AND_RELEVANT_THRESHOLDS"
    if (abs(gaps["LABEL"]) <= EPSILON
            and min(scores[(s, "LABEL")] for s in CHECKPOINTS)
            >= fractions.Fraction(3, 4)):
        return "ENCODING_COMPENSATION_PATTERN"
    if (abs(gaps["LABEL"]) >= DELTA
            and gaps["NEG"] * gaps["LABEL"] > 0
            and abs(gaps["NEG"] - gaps["LABEL"]) <= EPSILON):
        return "BINDING_COMPENSATION_PATTERN"
    return "MIXED_OR_UNRESOLVED_FUNCTIONAL_PATTERN"


def run_checks():
    ws = list(worlds())
    assert len(ORDERS) == 8 and len(ws) == 384
    assert all(
        sum(order[position] == c for order in ORDERS) == 2
        for c in range(4) for position in range(4)
    )
    checks = 0
    for world in ws:
        rows = {view: records(world, view) for view in VIEWS}
        compatible = {view: consistent_maps(rows[view]) for view in VIEWS}
        assert all(compatible[v] == (world["mapping"],) for v in VIEWS)
        assert all(len(rows[v]) == 12 for v in VIEWS)
        assert (collections.Counter(x[1] for x in rows["NEG"])
                == collections.Counter(x[1] for x in rows["LABEL"])
                == collections.Counter(x[1] for x in rows["MAP"])
                == collections.Counter({label: 3 for label in LABELS}))
        for c in range(4):
            neg = render(world, "NEG", c)
            direct = render(world, "LABEL", c)
            assert len(neg.encode("utf-8")) == len(direct.encode("utf-8"))
            assert (BLOCKS[world["block"]]["query"][c]
                    not in BLOCKS[world["block"]]["train"])
            checks += 1

    manifest = prompt_manifest()
    formal_records = sum(x["formal_records"] for x in manifest.values())
    unique = sum(x["formal_unique_prompts"]
                 + x["qualification_unique_prompts"] for x in manifest.values())
    assert formal_records == 9216 and unique == 9288
    no_evidence = []
    for c in range(4):
        no_evidence.append(sum(p[c] == "A" for p in PERMUTATIONS) / 24)
    assert no_evidence == [0.25] * 4
    toys = {}
    all_scores = {}
    for kind in ("encoder", "binding", "surface_mimic",
                 "basic_floor", "no_stage_gap"):
        scores = toy_scores(kind)
        all_scores[kind] = scores
        toys[kind] = dict(score_summary(scores), decision=classify(scores))
    raw_encoder = [all_scores["encoder"][(s, "NEG")] for s in CHECKPOINTS]
    raw_binding = [all_scores["binding"][(s, "NEG")] for s in CHECKPOINTS]
    assert raw_encoder == raw_binding
    assert toys["encoder"]["primary_I"] == 0.75
    assert toys["binding"]["primary_I"] == 0.0
    assert all_scores["encoder"] == all_scores["surface_mimic"]
    assert toys["basic_floor"]["decision"].startswith("BASIC_")
    assert toys["no_stage_gap"]["decision"].startswith("SMALL_")

    representative = ws[0]
    primary_range_width = 4.0
    epsilon, alpha = 0.05, 0.05
    conservative_n = math.ceil(
        primary_range_width ** 2 * math.log(2 / alpha) / (2 * epsilon ** 2))
    return {
        "origin": ORIGIN,
        "actual_model_calls": 0,
        "actual_GPU_training_or_API": 0,
        "design_status": "CPU_LOGIC_CHECKS_PASS_NOT_A_MODEL_RESULT",
        "population": {
            "label_bijections": 24, "balanced_presentation_orders": 8,
            "lexical_blocks": 2, "episodes": len(ws),
            "heldout_queries_per_episode": 4,
            "estimand": "Exact averages over this prespecified finite grid",
            "not_independent_training_trajectories": True,
            "no_population_CI_or_power_claim": True,
        },
        "logic_checks": {
            "all_three_views_same_unique_consistent_map": len(ws),
            "NEG_LABEL_equal_record_count_and_global_label_frequency": len(ws),
            "MAP_also_matches_record_count_label_frequency_and_order": len(ws),
            "NEG_LABEL_equal_UTF8_length_query_pairs": checks,
            "balanced_order_positions": True,
            "heldout_input_combinations": True,
            "word_category_membership_supplied_to_every_view": True,
            "information_equivalence_is_relative_to_explicit_shared_prior": True,
            "Bayes_accuracy_after_full_demonstrations": 1.0,
            "no_evidence_accuracy_under_balanced_mappings": 0.25,
        },
        "prompt_manifest": manifest,
        "future_budget_proposed_not_allocated": {
            "formal_condition_records": formal_records,
            "qualification_condition_records": 72,
            "unique_forward_requests_including_qualification": unique,
            "max_padded_input_tokens_per_forward": 512,
            "max_padded_input_tokens": unique * 512,
            "output_generated_tokens": 0,
            "model_weight_download_bytes_cap": 9000000000,
            "GPU_rental_wall_seconds_cap": 7200,
            "rental_cost_cap_CNY": 30,
            "not_a_completion_time_or_current_price_quote": True,
            "training_steps": 0, "paid_API": 0,
        },
        "finite_grid_thresholds_proposed": {
            "relevant_effect": float(DELTA), "small_effect": float(EPSILON),
            "formal_MAP_min_accuracy_each_checkpoint": 0.85,
            "qualification_MAP_min_correct_of_32_each_checkpoint": 28,
            "cue_controls_all_4_each_checkpoint": True,
        },
        "broader_random_population_precision_illustration": {
            "method": "Hoeffding bound for independent episode effects",
            "effect_range": [-2, 2], "half_width": epsilon,
            "two_sided_error_probability": alpha,
            "sufficient_worst_case_episodes": conservative_n,
            "not_a_power_estimate": True,
            "not_allocated": True,
        },
        "stipulated_toy_policies_NOT_MODEL_RESULTS": toys,
        "internal_mechanism_nonidentifiability_counterexample": {
            "encoder_and_surface_mimic_identical_scores": True,
            "different_semantic_and_reward_ignoring_count_algorithms": True,
            "consequence": "Only functional compensation, not a unique internal circuit.",
        },
        "worked_example": {
            "mapping": dict(zip(CLASSES, representative["mapping"])),
            "query_target": representative["mapping"][0],
            "prompts": {v: render(representative, v, 0) for v in VIEWS},
        },
        "case_definition_sha256": stable_hash({
            "blocks": BLOCKS, "orders": ORDERS, "labels": LABELS,
            "classes": CLASSES, "header": HEADER,
            "checkpoints": CHECKPOINTS,
        }),
        "limits": [
            "Replay teaching examples, not feedback to the model's own actions.",
            "One model lineage and two stages, not a universal developmental law.",
            "New input combinations under a fixed schema, not persistent strategy transfer.",
            "Canonicalization changes computation/format but no task information.",
            "MAP is a positive-control scaffold, never a claim of autonomous learning.",
            "Byte-length equality is not token-length equality; check pinned tokenizer.",
            "No new experiment is approved by running this CPU design checker.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = run_checks()
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(json.dumps({"origin": ORIGIN, "saved": str(args.out),
                          "actual_model_calls": 0,
                          "case_definition_sha256": result["case_definition_sha256"]}))
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
