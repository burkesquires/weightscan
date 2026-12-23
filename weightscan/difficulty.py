"""Fixed v1 arithmetic difficulty bands. Generation uses no recorded answers."""
from hashlib import sha256


CALIBRATION_SUITE = "arithmetic-difficulty-120-v1"
# Digits in each operand. Products in the shortest band start at 51 to
# separate them from the earlier 11–49 multiplication questions.
BANDS = {
    **{f"a{n}": ("add", n, n) for n in (5, 6, 7, 8, 10)},
    **{f"m{a}{b}": ("multiply", a, b) for a, b in ((2, 1), (3, 1), (4, 1), (2, 2), (3, 2))},
}


def questions(prefix, bands, count, exclude=()):
    """Use independent, reproducible streams per split and band."""
    used = {(op, tuple(sorted(args))) for _, op, args in exclude}
    for band in bands:
        op, left, right = BANDS[band]
        lower = 51 if band == "m21" else 10 ** (left - 1)
        other = 2 if right == 1 else 10 ** (right - 1)
        i = 0
        for attempt in range(10000):
            seed = f"weightscan-difficulty-v1/{prefix}/{band}/{attempt}".encode()
            raw = sha256(seed).digest()
            a = lower + int.from_bytes(raw[:16], "big") % (10**left - lower)
            b = other + int.from_bytes(raw[16:], "big") % (10**right - other)
            key = op, tuple(sorted((a, b)))
            if key in used:
                continue
            if op == "add" and not any(int(x) + int(y) >= 10 for x, y in zip(str(a), str(b))):
                continue
            used.add(key)
            i += 1
            yield f"{prefix}-{band}-{i}", op, [a, b]
            if i == count:
                break
        else:
            raise ValueError(f"Insufficient distinct problems in {band}")


CALIBRATION = tuple(questions("calibration", BANDS, 12))

# Frozen from calibration on the 1.5B pure and mixed baselines. Neither
# subsequent runs nor additions to the suite registry can change these items.
CHALLENGE_SUITE = "arithmetic-challenge-120-v1"
SELECTED = ("a6", "a5", "m22", "m41")
CHALLENGE = tuple(questions("challenge", SELECTED, 30, CALIBRATION))
