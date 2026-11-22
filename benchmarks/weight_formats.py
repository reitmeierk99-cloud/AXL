"""Shared backend formats and the experiment block."""
from axl.weight_formats import Matrix, encode_rows


def block(x,matrices,check=None):
    gate,up,down = matrices
    a = gate(x)
    if check: check(1,a)
    act = a*a.sigmoid()
    if check: check(2,act)
    b = up(x)
    if check: check(4,b)
    mixed = act*b
    if check: check(5,mixed)
    out = down(mixed)
    if check: check(7,out)
    return out
