"""Branch ordering and learning-rate schedules for the SC-dLLM recipes."""

import math
import random


def branches(cfg):
    seed = cfg["curriculum_seed"]
    rng = random.Random(seed)
    max_updates = int(cfg["max_updates"])
    fraction = float(cfg.get("d_fraction", 0.5))

    if "endpoint_init_updates" in cfg:
        init_updates = min(int(cfg["endpoint_init_updates"]), max_updates)
        result = ["D"] * init_updates
        remaining = max_updates - init_updates
        interval_size = int(cfg.get("curriculum_interval_size", 250))
        if interval_size <= 0:
            interval_size = max(1, remaining)
        for interval, start in enumerate(range(0, remaining, interval_size)):
            span = min(interval_size, remaining - start)
            count = int((start + span) * fraction) - int(start * fraction)
            chunk = ["D"] * count + ["BB_IID"] * (span - count)
            random.Random(seed + interval).shuffle(chunk)
            result.extend(chunk)
        return result

    result = ["D"] * 1000
    for size in ((2000, 3000) if cfg["parallel"] == "fsdp" else (5000,)):
        tail = ["D"] * (size // 2) + ["BB_IID"] * (size // 2)
        rng.shuffle(tail)
        result.extend(tail)
    interval_size = 250
    for interval, start in enumerate(range(6000, max_updates, interval_size)):
        positions = list(range(interval_size))
        random.Random(seed + interval).shuffle(positions)
        count = int((interval + 1) * interval_size * fraction) - int(interval * interval_size * fraction)
        discrete = set(positions[:count])
        result.extend("D" if i in discrete else "BB_IID"
                      for i in range(min(interval_size, max_updates - start)))
    return result


def learning_rate(cfg, step):
    rate = float(cfg["learning_rate"])
    schedule = cfg.get("lr_schedule")
    if schedule is not None:
        warmup = int(cfg.get("warmup_updates", 0))
        if warmup > 0 and step < warmup:
            return rate * step / warmup
        if schedule == "constant":
            return rate
        if schedule == "cosine":
            min_lr = float(cfg.get("min_learning_rate", 1e-6))
            max_updates = max(int(cfg["max_updates"]), warmup + 1)
            progress = min(1.0, max(0.0, (step - warmup) / (max_updates - warmup)))
            return min_lr + 0.5 * (rate - min_lr) * (1.0 + math.cos(math.pi * progress))
        raise ValueError(f"Unknown lr_schedule: {schedule!r}")

    if cfg["parallel"] == "fsdp":
        if step <= 500:
            return rate * step / 500
        if step > 3000:
            return 1e-6 + 0.5 * (rate - 1e-6) * (1 + math.cos(math.pi * (step - 3000) / 3000))
    warmup = cfg.get("warmup_updates", 0)
    return rate * step / warmup if step < warmup else rate
