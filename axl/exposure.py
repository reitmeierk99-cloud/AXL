"""Count actual sampler visits, including repeated visits and short microbatches."""
class Exposure:
    def __init__(self):
        self.rows = []
        self.counts = {}

    @property
    def active(self):
        return bool(self.rows)

    def bind(self, turns, split):
        for key,mask in zip(split["ids"],split["inputs"]["mask"],strict=True):
            turn = turns[int(key.split(":",1)[0])-1]
            self.rows.append((turn.group,sum(mask)))
            self.counts.setdefault(turn.group, [0,0])

    def observe(self, indices):
        for index in indices:
            group, tokens = self.rows[index]
            counts = self.counts[group]
            counts[0] += 1
            counts[1] += tokens

    def snapshot(self):
        return {group:dict(examples=n,scored_tokens=t) for group,(n,t) in self.counts.items()}
