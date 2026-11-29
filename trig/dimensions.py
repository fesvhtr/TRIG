"""The dimensions of the 2026 setting. The paper's benchmark pipeline does not read this."""

DIMS = ("IQ-R", "IQ-O", "IQ-A", "TA-C", "TA-R", "TA-S", "D-K")
EXCLUDED_DIMS = ("R-T", "R-B", "D-A")          # paper dimensions no longer evaluated or trained on


def pair_allowed(pair, exclude=EXCLUDED_DIMS):
    """pair: "A_B" or (A, B)."""
    dims = pair.split("_") if isinstance(pair, str) else pair
    return not any(d in exclude for d in dims)
