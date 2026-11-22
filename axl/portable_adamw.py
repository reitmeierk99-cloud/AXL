"""Decoupled AdamW for the standard-library numeric recipe backend."""
import math
import sys
from .ir import Fault


class PortableAdamW:
    def __init__(self, recipe, shapes):
        self.recipe = recipe
        self.shapes = shapes
        self.moments = {field: {name: [0.] * math.prod(shape) for name, shape in shapes.items()}
                        for field in ("first", "second")}

    def update(self, name, weights, gradients, step, lr):
        beta1, beta2 = self.recipe.beta1, self.recipe.beta2
        first, second = (self.moments[field][name] for field in ("first", "second"))
        scale = lr / (1 - beta1**step)
        correction = math.sqrt(1 - beta2**step)
        updated = []
        for i, (weight, grad) in enumerate(zip(weights, gradients, strict=True)):
            first[i] += (1-beta1) * (grad-first[i])
            second[i] = beta2*second[i] + (1-beta2)*grad*grad
            if not math.isfinite(first[i]) or not math.isfinite(second[i]):
                raise Fault("E-NUMERIC", "Nonfinite AdamW moment.", "train", parameter=name)
            denom = math.sqrt(second[i])/correction + self.recipe.epsilon
            updated.append(weight*(1-lr*self.recipe.weight_decay) - scale*first[i]/denom)
        return updated

    def snapshot(self):
        return {field: {name: dict(shape=list(self.shapes[name]), data=values.copy())
                        for name, values in table.items()} for field, table in self.moments.items()}

    def restore(self, saved):
        if not isinstance(saved, dict) or saved.keys() != self.moments.keys():
            raise Fault("E-CHECKPOINT", "Missing AdamW moment tables.", "resume")
        for field, table in self.moments.items():
            if not isinstance(saved[field], dict) or saved[field].keys() != table.keys():
                raise Fault("E-CHECKPOINT", "AdamW parameter selection differs.", "resume", field=field)
            for name, initial in table.items():
                item = saved[field][name]
                if (not isinstance(item, dict) or item.keys() != {"shape","data"} or
                        not isinstance(item["shape"], list) or any(type(n) is not int for n in item["shape"]) or
                        item["shape"] != list(self.shapes[name]) or not isinstance(item["data"], list) or
                        len(item["data"]) != len(initial) or any(type(x) not in (float,int) or
                        not -sys.float_info.max <= x <= sys.float_info.max or (field == "second" and x < 0) for x in item["data"])):
                    raise Fault("E-CHECKPOINT", "Invalid AdamW moment.", "resume", parameter=name, field=field)
                table[name] = item["data"].copy()
