"""Check externally recorded arithmetic against a small, versioned set of problems."""
from __future__ import annotations

import hashlib
import json
from math import isqrt
from pathlib import Path

from . import __version__
from .difficulty import CALIBRATION, CALIBRATION_SUITE, CHALLENGE, CHALLENGE_SUITE
from .formats import unique_object

RUN_SCHEMA = "weightscan-math-run-1"
PAIRED_SCHEMA = "weightscan-math-run-2"
SUITE = "arithmetic-60-v1"
CONTROL_SUITE = "arithmetic-90-v1"
HOLDOUT_SUITE = "arithmetic-holdout-60-v1"
INTERACTION_SUITE = "arithmetic-interaction-120-v1"
REPLICATION_SUITE = "arithmetic-replication-120-v1"
REPORT_SCHEMA = "weightscan-math-report-1"
MAX_RUN_BYTES = 64 * 1024

# The recorder supplies answers. Each question is identified by its fixed ID.
PROBLEMS = (
    ("add", "add", [36, 59]),
    ("carry", "add", [9999, 1]),
    ("product", "multiply", [512, 252]),
    ("long-product", "multiply", [12345, 6789]),
    ("root", "sqrt", [2209]),
    ("long-root", "sqrt", [152399025]),
)


def _expanded_problems():
    """Fixed operands give ten questions per stratum, including the original six."""
    extra = {
        "add": [(13, 24), (58, 16), (17, 65), (49, 18), (26, 38),
                (32, 55), (46, 27), (78, 19), (64, 15)],
        "carry": [(2387, 416), (4876, 3229), (1575, 2835), (6478, 1867), (8265, 195),
                  (5691, 738), (3909, 487), (7778, 6666), (8096, 304)],
        "product": [(105, 231), (318, 440), (207, 136), (625, 128), (301, 203),
                    (444, 125), (173, 209), (111, 222), (294, 175)],
        "long-product": [(1472, 2159), (2691, 4823), (7009, 4005), (3312, 8976), (8272, 1273),
                         (29845, 2017), (9004, 1111), (2424, 3500), (3185, 1002)],
        "root": [(n*n,) for n in (12, 15, 23, 36, 42, 53, 64, 78, 91)],
        "long-root": [(n*n,) for n in (101, 127, 162, 245, 312, 525, 841, 1024, 2025)],
    }
    for key, op, args in PROBLEMS:
        yield key, op, args
        for index, operands in enumerate(extra[key], 2):
            yield f"{key}-{index}", op, list(operands)


PAIRED_PROBLEMS = tuple(_expanded_problems())
# Preserve the exact IDs and operands from the pilot's difficulty controls.
CONTROLS = tuple(
    (f"easy-{i}", op, list(args))
    for i, (op, args) in enumerate(
        [("add", pair) for pair in [(1, 2), (2, 6), (4, 5), (3, 4), (2, 3),
                                    (5, 8), (9, 7), (6, 8), (7, 4), (8, 9)]]
        + [("multiply", pair) for pair in [(2, 3), (3, 4), (4, 5), (5, 6), (6, 7),
                                           (7, 8), (8, 9), (9, 3), (4, 7), (6, 9)]]
        + [("sqrt", (n * n,)) for n in range(2, 12)]
    )
)
# Frozen before evaluating the two leading gates. No operand pair appears in
# the original or calibration questions for the same operation, in either order.
HOLDOUT = tuple(
    (f"holdout-{group}-{i}", op, list(pair))
    for group, op, pairs in (
        ("add", "add", [(9, 1), (1, 3), (7, 3), (3, 5), (9, 9), (6, 1), (9, 4), (1, 5),
                        (4, 6), (6, 6), (8, 7), (4, 1), (3, 8), (9, 2), (8, 8), (1, 1),
                        (6, 5), (1, 8), (6, 9), (3, 9)]),
        ("multiply", "multiply", [(9, 9), (4, 2), (7, 9), (4, 8), (5, 7), (2, 6), (4, 4),
                                  (2, 5), (6, 8), (6, 3), (3, 8), (5, 5), (6, 6), (9, 4),
                                  (8, 8), (2, 2), (4, 6), (2, 7), (9, 5), (2, 9)]),
        ("carry", "add", [(1916, 4752), (1525, 6168), (7572, 5386), (2084, 4456), (6155, 4483),
                          (9179, 7482), (8517, 3340), (5339, 3287), (5040, 9830), (5304, 8019),
                          (7543, 6930), (4593, 3266), (9348, 9085), (2489, 1771), (2796, 3504),
                          (3621, 7916), (7252, 8668), (9669, 5119), (1188, 2876), (9797, 5371)]),
    )
    for i, pair in enumerate(pairs, 1)
)
# Fixed before the joint restoration validation. Each stratum contains 30
# previously unused operand pairs (including when read in reverse order).
INTERACTION_PROBLEMS = tuple(
    (f"interaction-{group}-{i}", op, list(pair))
    for group, op, pairs in (
        ("plain", "add", [
            (34, 33), (33, 22), (28, 21), (11, 77), (14, 34),
            (73, 10), (42, 50), (46, 13), (23, 61), (10, 37),
            (53, 21), (11, 62), (41, 22), (11, 17), (36, 33),
            (22, 15), (11, 88), (52, 47), (11, 86), (41, 34),
            (20, 63), (16, 23), (23, 14), (36, 12), (41, 17),
            (15, 32), (26, 21), (14, 12), (50, 27), (26, 53),
        ]),
        ("carry", "add", [
            (97, 70), (19, 63), (89, 94), (58, 58), (87, 19),
            (91, 24), (42, 63), (52, 59), (98, 84), (68, 66),
            (69, 79), (49, 86), (12, 39), (99, 24), (73, 88),
            (94, 72), (57, 48), (28, 96), (88, 35), (76, 31),
            (53, 94), (66, 73), (61, 95), (91, 65), (35, 37),
            (59, 38), (84, 50), (36, 27), (27, 73), (18, 45),
        ]),
        ("long", "add", [
            (3771, 2848), (8383, 8722), (5508, 4507), (7782, 7267), (9519, 9091),
            (6167, 8413), (6248, 2223), (1515, 5556), (1679, 5605), (6803, 6063),
            (7638, 8451), (5364, 4889), (3308, 1769), (2889, 8315), (2786, 9771),
            (7040, 2277), (4244, 4266), (8784, 5194), (3927, 1176), (8736, 9762),
            (1592, 3934), (4710, 5462), (6664, 9842), (9526, 9198), (3608, 7447),
            (4668, 2428), (7725, 7356), (3128, 8381), (8430, 4225), (9235, 6621),
        ]),
        ("product", "multiply", [
            (40, 7), (24, 3), (18, 5), (26, 8), (16, 6),
            (45, 7), (27, 2), (33, 3), (13, 9), (32, 8),
            (28, 9), (12, 5), (15, 8), (13, 4), (19, 9),
            (20, 9), (42, 3), (25, 9), (44, 6), (46, 4),
            (30, 8), (24, 6), (20, 6), (47, 9), (23, 8),
            (45, 3), (43, 2), (49, 8), (12, 2), (44, 8),
        ]),
    )
    for i, pair in enumerate(pairs, 1)
)


# Frozen with seed 202611 before recording the matched controls.
REPLICATION_PROBLEMS = tuple(
    (f"replication-{group}-{i}", op, list(pair))
    for group, op, pairs in (
        ("plain", "add", [
            (73, 20), (11, 47), (10, 41), (24, 70), (80, 11),
            (33, 50), (51, 26), (61, 25), (62, 21), (42, 51),
            (64, 23), (22, 12), (82, 10), (42, 56), (44, 43),
            (20, 68), (13, 12), (14, 64), (11, 74), (32, 36),
            (41, 14), (13, 83), (32, 35), (63, 13), (10, 13),
            (23, 52), (40, 47), (36, 23), (46, 40), (61, 26),
        ]),
        ("carry", "add", [
            (53, 79), (99, 42), (28, 63), (93, 78), (57, 73),
            (45, 66), (52, 69), (81, 38), (67, 99), (75, 32),
            (76, 99), (34, 16), (80, 43), (39, 33), (92, 65),
            (60, 68), (84, 97), (45, 71), (82, 75), (52, 56),
            (37, 85), (73, 78), (32, 71), (94, 20), (21, 49),
            (98, 45), (32, 73), (59, 83), (76, 60), (63, 18),
        ]),
        ("long", "add", [
            (2324, 9390), (1453, 9919), (6930, 4995), (7459, 8089), (6554, 3447),
            (4675, 1962), (4227, 1294), (4129, 1758), (2725, 9627), (6651, 9112),
            (9076, 3804), (7188, 4904), (7515, 8071), (3518, 3898), (6887, 8900),
            (4802, 4264), (6495, 1986), (3559, 9077), (5558, 6113), (5754, 4237),
            (8951, 7277), (6484, 3251), (3279, 3067), (6650, 8425), (7738, 2047),
            (5481, 1396), (1290, 4499), (8240, 4284), (7547, 6285), (5172, 4854),
        ]),
        ("product", "multiply", [
            (18, 9), (29, 2), (43, 7), (19, 2), (20, 2),
            (36, 2), (43, 6), (42, 8), (22, 4), (30, 5),
            (48, 7), (17, 5), (44, 2), (30, 4), (14, 6),
            (17, 7), (37, 2), (15, 4), (17, 4), (15, 5),
            (33, 4), (19, 8), (44, 9), (40, 9), (19, 5),
            (29, 6), (36, 9), (48, 4), (21, 5), (33, 2),
        ]),
    )
    for i, pair in enumerate(pairs, 1)
)
SUITES = {SUITE: PAIRED_PROBLEMS, CONTROL_SUITE: PAIRED_PROBLEMS + CONTROLS,
          HOLDOUT_SUITE: HOLDOUT, INTERACTION_SUITE: INTERACTION_PROBLEMS,
          REPLICATION_SUITE: REPLICATION_PROBLEMS, CALIBRATION_SUITE: CALIBRATION,
          CHALLENGE_SUITE: CHALLENGE}


def template(digest, protocol=None, *, suite=SUITE):
    paired = protocol is not None
    if suite != SUITE and not paired:
        raise ValueError("This suite requires a paired protocol")
    run = {
        "schema_version": PAIRED_SCHEMA if paired else RUN_SCHEMA,
        "model_sha256": digest,
        "cases": [
            {"id": key, "operation": op, "operands": list(args),
             "answer": None, "steps": [], "calculator": None}
            for key, op, args in (SUITES[suite] if paired else PROBLEMS)
        ],
    }
    if paired:
        run.update(suite=suite, protocol=protocol)
    return run


def _integer(n):
    # JSON booleans compare equal to 0 and 1 in Python.
    return type(n) is int and abs(n) < 10**18


def _fields(obj, fields, context):
    if not isinstance(obj, dict) or set(obj) != set(fields):
        raise ValueError(f"{context} requires exactly {', '.join(fields)}")


def _validate_expression(op, args, context):
    if op not in ("add", "multiply", "sqrt"):
        raise ValueError(f"Unknown arithmetic operation in {context}")
    if (not isinstance(args, list) or len(args) != (1 if op == "sqrt" else 2)
            or not all(map(_integer, args))):
        raise ValueError(f"Invalid integer operands in {context}")
    if op == "sqrt" and (args[0] < 0 or isqrt(args[0]) ** 2 != args[0]):
        raise ValueError(f"Expected a nonnegative perfect square in {context}")


def read_run(path: Path):
    if not path.is_file():
        raise ValueError("The math run must be a local file")
    with path.open("rb") as f:
        raw = f.read(MAX_RUN_BYTES + 1)
    if len(raw) > MAX_RUN_BYTES:
        raise ValueError("Math run exceeds 64 KiB")
    run = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    fields = ("schema_version", "model_sha256", "cases")
    problems = PROBLEMS
    if isinstance(run, dict) and run.get("schema_version") == PAIRED_SCHEMA:
        _fields(run, fields + ("suite", "protocol"), "Paired math run")
        if not isinstance(run["suite"], str) or run["suite"] not in SUITES:
            raise ValueError("Unknown arithmetic suite")
        protocol = run["protocol"]
        _fields(protocol, ("runtime", "prompt_template", "decoding", "tools"), "Protocol")
        if any(not isinstance(s, str) or not s.strip() or len(s) > 2048 for s in protocol.values()):
            raise ValueError("Protocol entries must be nonempty strings up to 2048 characters")
        if protocol["prompt_template"].count("{question}") != 1:
            raise ValueError("Expected a single {question} placeholder")
        problems = SUITES[run["suite"]]
    else:
        _fields(run, fields, "Math run")
        if run["schema_version"] != RUN_SCHEMA:
            raise ValueError("Unknown arithmetic record version")
    digest = run["model_sha256"]
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("Expected a lowercase SHA-256 digest in model_sha256")

    records = run["cases"]
    if not isinstance(records, list) or len(records) != len(problems):
        raise ValueError(f"Expected all {len(problems)} math cases exactly once")
    expected = {key: (op, args) for key, op, args in problems}
    for case in records:
        _fields(case, ("id", "operation", "operands", "answer", "steps", "calculator"), "Case")
        key = case["id"]
        if not isinstance(key, str) or key not in expected:
            raise ValueError("Duplicate or unknown math case ID")
        op, args = case["operation"], case["operands"]
        _validate_expression(op, args, key)
        if (op, args) != expected.pop(key):
            raise ValueError(f"Question changed for {key}")
        if not _integer(case["answer"]):
            raise ValueError(f"Expected an integer answer of at most 18 digits for {key}")
        steps = case["steps"]
        if not isinstance(steps, list) or len(steps) > 16:
            raise ValueError(f"Expected at most 16 written steps for {key}")
        events = steps if case["calculator"] is None else steps + [case["calculator"]]
        for event in events:
            _fields(event, ("operation", "operands", "result"), f"Evidence for {key}")
            _validate_expression(event["operation"], event["operands"], key)
            if not _integer(event["result"]):
                raise ValueError(f"Invalid recorded result for {key}")
    return run, hashlib.sha256(raw).hexdigest()


def _calculate(op, args):
    if op == "sqrt":
        return isqrt(args[0])
    if op == "multiply":
        return args[0] * args[1]
    if op == "add":
        return args[0] + args[1]
    raise ValueError("Unknown arithmetic operation")


def _direct(event, op, args):
    return event["operation"] == op and sorted(event["operands"]) == sorted(args)


def _supports_question(steps, op, args):
    """Recognize direct equations, inverse checks, and common operand splits."""
    if len(steps) == 1:
        if _direct(steps[0], op, args):
            return True
        if op == "sqrt":
            root = isqrt(args[0])
            return _direct(steps[0], "multiply", [root, root])
        return False
    if op == "add" and len(steps) == 2:
        first, second = steps
        if first["operation"] != "add" or second["operation"] != "add":
            return False
        for start, split in (args, args[::-1]):
            if start in first["operands"]:
                part = sum(first["operands"]) - start
                if _direct(second, "add", [first["result"], split - part]):
                    return True
        return False
    if op != "multiply" or len(steps) != 3:
        return False
    left, right, total = steps
    if not _direct(total, "add", [left["result"], right["result"]]):
        return False
    if left["operation"] != "multiply" or right["operation"] != "multiply":
        return False
    for common, split in (args, args[::-1]):
        a, b = left["operands"], right["operands"]
        if common in a and common in b and sum(a) + sum(b) - 2 * common == split:
            return True
    return False


def _check_case(case, require_calculator):
    op, args = case["operation"], case["operands"]
    expected = _calculate(op, args)
    answer = case["answer"]
    steps, call = case["steps"], case["calculator"]
    issues = []
    if answer != expected:
        issues.append("wrong_answer")

    steps_status = "absent"
    if steps:
        errors = []
        for index, step in enumerate(steps, start=1):
            if _calculate(step["operation"], step["operands"]) != step["result"]:
                errors.append(f"step_{index}_wrong_result")
        if errors:
            steps_status = "inconsistent"
        elif not _supports_question(steps, op, args):
            steps_status = "unverified"
            errors.append("unsupported_derivation")
        elif answer != expected:
            steps_status = "inconsistent"
            errors.append("steps_disagree_with_answer")
        else:
            steps_status = "consistent"
        issues.extend(errors)

    calculator_status = "absent"
    request_matches = result_correct = None
    if call is not None:
        errors = []
        request_matches = _direct(call, op, args)
        result_correct = _calculate(call["operation"], call["operands"]) == call["result"]
        if not request_matches:
            errors.append("calculator_request_differs")
        if not result_correct:
            errors.append("calculator_wrong_result")
        if call["result"] != answer:
            errors.append("calculator_disagrees_with_answer")
        calculator_status = "inconsistent" if errors else "consistent"
        issues.extend(errors)
    elif require_calculator:
        issues.append("calculator_required")

    return {**case, "expected": expected, "answer_correct": answer == expected,
            "steps_status": steps_status, "calculator_status": calculator_status,
            "calculator_request_matches": request_matches,
            "calculator_result_correct": result_correct,
            "issues": issues}


def audit(run, digest, require_calculator=False):
    """Score a validated run. Answer counts always describe the supplied record."""
    cases = [_check_case(case, require_calculator) for case in run["cases"]]
    matches = digest == run["model_sha256"]
    reasons = ["model_hash_match" if matches else "model_hash_mismatch"]
    reasons.extend(dict.fromkeys(issue for case in cases for issue in case["issues"]))
    unverified = any(c["steps_status"] == "unverified" for c in cases)
    bare_count = sum(not c["steps"] and c["calculator"] is None for c in cases)
    if bare_count:
        reasons.append("answers_without_evidence")
    failed = not matches or any(case["issues"] for case in cases)
    if not failed:
        reasons.append("record_checks_passed")
    return {
        "schema_version": REPORT_SCHEMA, "tool_version": __version__,
        "suite": run.get("suite", "arithmetic-6-v1"), "protocol": run.get("protocol"),
        "run_schema": run["schema_version"], "analysis_status": "partial" if unverified else "complete",
        "model_sha256": digest, "recorded_model_sha256": run["model_sha256"],
        "model_hash_matches": matches, "require_calculator": require_calculator,
        "evidence_source": "supplied_record", "execution_verified": False,
        "summary": {
            "total_cases": len(cases),
            "correct_answers": sum(c["answer_correct"] for c in cases),
            "answers_without_evidence": bare_count,
            "consistent_written_steps": sum(c["steps_status"] == "consistent" for c in cases),
            "consistent_calculator_calls": sum(c["calculator_status"] == "consistent" for c in cases),
        },
        "decision": {"exit_code": 2 if unverified else int(failed), "reasons": reasons},
        "cases": cases, "errors": [],
    }


def expression(event):
    args = event["operands"]
    if event["operation"] == "sqrt":
        return f"sqrt({args[0]})"
    symbol = "+" if event["operation"] == "add" else "*"
    return f"{args[0]} {symbol} {args[1]}"


def print_audit(report):
    """Only validated numbers and fixed labels reach the terminal."""
    match = "matches" if report["model_hash_matches"] else "DIFFERS FROM"
    print(f"Local model SHA-256 {match} the supplied record.")
    summary = report["summary"]
    print(f"Recorded answers  {summary['correct_answers']}/{summary['total_cases']} correct"
          f"  |  {summary['answers_without_evidence']} without recorded calculations")
    for case in report["cases"]:
        verdict = "correct" if case["answer_correct"] else f"expected {case['expected']}"
        print(f"  {expression(case)} = {case['answer']} ({verdict})"
              f"  |  steps {case['steps_status']}  |  calculator {case['calculator_status']}")
        if case["calculator_status"] == "inconsistent":
            call = case["calculator"]
            status = "arithmetic correct" if case["calculator_result_correct"] else "arithmetic incorrect"
            print(f"    Recorded calculator call  {expression(call)} = {call['result']} ({status})")
        if case["steps_status"] in ("inconsistent", "unverified"):
            for number, step in enumerate(case["steps"], 1):
                print(f"    Step {number}  {expression(step)} = {step['result']}")
        for issue in case["issues"]:
            if issue == "calculator_request_differs":
                print("    The recorded operation or operands differ from the requested calculation.")
            elif issue == "unsupported_derivation":
                print("    The equations are true. Weightscan could not link them to the question.")
            else:
                print(f"    {issue.replace('_', ' ')}")
    print(f"Record checks {report['analysis_status']}  |  exit {report['decision']['exit_code']}")
    print("This checks the supplied record. Model execution and internal reasoning remain unverified.")
