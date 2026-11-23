"""Vector-Jacobian products for the stdlib numeric training operations."""
import math

from .ir import Fault


def backward(tape, loss, leaves, names, reader):
    adjoints = {id(loss): [1.]}

    def buffer(array):
        key = id(array)
        if key not in adjoints:
            adjoints[key] = [0.] * len(array.data)
        return adjoints[key]

    for ins, args, result, function in reversed(tape):
        grad = adjoints.pop(id(result), None)
        if grad is None:
            continue
        if any(not math.isfinite(v) for v in grad):
            raise Fault("E-NUMERIC", "Nonfinite adjoint.", location=reader.location(ins.offset, function=function))
        op = ins.op
        if op in ("argmax_class", "accuracy"):
            continue
        a = args[0]
        da = buffer(a)
        if op in ("sum_all", "tensor_to_scalar"):
            for i in range(len(da)):
                da[i] += grad[0]
        elif op == "relu":
            for i, point in enumerate(a.data):
                if point.value > 0:
                    da[i] += grad[i]
        elif op == "cross_entropy":
            rows, width = a.shape
            for row in range(rows):
                start = row * width
                logits = a.data[start:start + width]
                peak = max(x.value for x in logits)
                exp = [math.exp(x.value - peak) for x in logits]
                total = sum(exp)
                target = args[1].data[row].value
                for col, v in enumerate(exp):
                    da[start + col] += grad[0] * ((v / total) - (col == target)) / rows
        else:
            b = args[1]
            db = buffer(b)
            if op == "matmul":
                rows, inner, cols = math.prod(a.shape[:-1]), a.shape[-1], b.shape[1]
                for i in range(rows):
                    for k in range(inner):
                        ai = i * inner + k
                        for j in range(cols):
                            bi = k * cols + j
                            g = grad[i * cols + j]
                            da[ai] += g * b.data[bi].value
                            db[bi] += g * a.data[ai].value
            elif op in ("add", "add_bias"):
                for i, g in enumerate(grad):
                    da[i] += g
                    db[i % len(db)] += g
            elif op == "mul":
                for i, g in enumerate(grad):
                    da[i] += g * b.data[i].value
                    db[i] += g * a.data[i].value
            elif op == "mse":
                for i, x in enumerate(a.data):
                    g = grad[0] * (2 * (x.value - b.data[i].value) / len(da))
                    da[i] += g
                    db[i] -= g
            else:
                raise Fault("E-CAPABILITY", f"No reverse rule for {op}.")
    gradients = {name: buffer(leaves[name]) for name in names}
    if any(not math.isfinite(g) for values in gradients.values() for g in values):
        raise Fault("E-NUMERIC", "Nonfinite leaf gradient.")
    return gradients
