"""Exclusive wall-clock timings for an opt-in, single-process CPU training profile."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from time import perf_counter

active = ContextVar("axl_phase_profile", default=None)


class TrainingProfile:
    def __init__(self):
        self.seconds = dict.fromkeys(("forward", "backward", "optimizer", "validation",
                                     "evaluation", "checkpoint_io", "other"), 0.0)
        self.weight_scans = 0
        self.weight_reuses = 0
        self.current = "other"

    def switch(self, name):
        now = perf_counter()
        self.seconds[self.current] += now - self.mark
        self.mark = now
        self.current = name

    @contextmanager
    def recording(self):
        token = active.set(self)
        self.mark = perf_counter()
        try:
            yield
        finally:
            self.switch("other")
            active.reset(token)

    @contextmanager
    def phase(self, name):
        previous = self.current
        self.switch(name)
        try:
            yield
        finally:
            self.switch(previous)


def phase(name):
    profile = active.get()
    return profile.phase(name) if profile is not None else nullcontext()


def finite(value, torch):
    profile = active.get()
    if profile is None:
        return torch.isfinite(value).all().item()
    with profile.phase("validation"):
        return torch.isfinite(value).all().item()
