"""Generate the CPU f64 parameter stream from a validated AXL initializer."""
import math
import random


def initial_values(shape, initializer):
    count = math.prod(shape)
    if initializer["init"] in ("zeros", "ones"):
        return [float(initializer["init"] == "ones")] * count
    # MT19937 single-word initialization and the CPU float64 two-word draw.
    mask = (1 << 32) - 1
    words = [initializer["seed"] & mask]
    for index in range(1, 624):
        previous = words[-1]
        words.append((1812433253 * (previous ^ (previous >> 30)) + index) & mask)
    rng = random.Random(0)
    rng.setstate((3, tuple(words + [624]), None))
    bound = math.sqrt(6 / sum(shape))
    result = []
    for _ in range(count):
        bits = (rng.getrandbits(32) << 32) | rng.getrandbits(32)
        unit = (bits & ((1 << 53) - 1)) / (1 << 53)
        result.append((2 * unit - 1) * bound)
    return result
