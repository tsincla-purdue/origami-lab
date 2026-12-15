"""Disposable bridge instrumentation, invoked only by scripts/benchmark-thought.sh."""

import copy
import json
import os
from time import perf_counter

import numpy as np

from . import continual_lifetime as worker
from .temporal_cache import peak_rss


class Stress(worker.Lifetime):
    def __init__(self, args, store, *rest):
        super().__init__(args, store, *rest)
        if (
            store.index != 3
            or store.active["decisions"] != 750
            or not (store.root / "synthetic-stress").exists()
        ):
            raise ValueError("Use a disposable verification fork only")
        s = self.memory.s
        template = max(s["pool"].values(), key=lambda m: len(m["path"]))
        s["pool"] = {}
        # Negative dates distinguish invented history. Keep the real hand clock.
        size = int(os.environ["SYNTHETIC_POOL"])
        for i in range(size):
            item = copy.deepcopy(template)
            start = (i - size) * 32
            for j, p in enumerate(item["path"]):
                p.update(episode=start, decision=start + j)
            item.update(
                sheet=start,
                birth=start + 31,
                id=f"X{i:05}",
                kind="ordinary" if i >= 896 else "interesting",
                recalls=0,
                last=None,
            )
            s["pool"][item["id"]] = item
        s["seen"] = max(0, size - 896)
        self.samples = []
        self.costs = []
        self.started = perf_counter()
        original = self.agent.decide

        def timed():
            t = perf_counter()
            result = original()
            self.samples.append((perf_counter() - t) * 1000)
            return result

        self.agent.decide = timed
        if self.memory.thought:
            for obj, key in [
                (self.memory.thought, "prepare"),
                (self.memory.observer, "prepare"),
                (self.memory, "thought_rank"),
            ]:
                times = []
                self.costs.append(times)
                fn = getattr(obj, key)

                def measure(*a, fn=fn, times=times):
                    t = perf_counter()
                    result = fn(*a)
                    times.append((perf_counter() - t) * 1000)
                    return result

                setattr(obj, key, measure)

    def commit(self, *args):
        status = super().commit(*args)
        n = len(self.samples)
        metrics = dict(
            n=n,
            median=np.median(self.samples),
            p95=np.percentile(self.samples, 95),
            choicesPerSecond=n / (perf_counter() - self.started),
            rss=peak_rss(),
            extraMeanMs=[np.mean(c) for c in self.costs],
            checkpoint=self.store.generation(self.store.index).stat().st_size,
        )
        (self.store.root / "bench.json").write_text(json.dumps(metrics))
        return status


if __name__ == "__main__":
    worker.Lifetime = Stress
    worker.main()
