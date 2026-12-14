"""Reproducible synthetic EC2 infrastructure telemetry generator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cloudsentinel.config.dataset_config import DatasetConfig
from cloudsentinel.ingestion.schema import ALL_COLUMNS, ANOMALY_SCENARIOS


@dataclass(frozen=True)
class _IncidentSpec:
    instance_idx: int
    start: int
    end: int
    scenario: str
    incident_id: str


def _ar1_process(length: int, phi: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Generate a stationary zero-mean AR(1) fluctuation series."""
    innovations = rng.normal(0.0, sigma, size=length)
    series = np.empty(length, dtype=np.float64)
    val = 0.0
    for idx in range(length):
        val = phi * val + innovations[idx]
        series[idx] = val
    return series


def _simulate_normal_instance(
    timestamps: pd.DatetimeIndex,
    instance_idx: int,
    instance_id: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate realistic normal baseline telemetry for a single EC2 instance."""
    n = len(timestamps)
    hours = timestamps.hour.to_numpy(dtype=np.float64) + timestamps.minute.to_numpy(dtype=np.float64) / 60.0
    phase_shift = instance_idx * 0.75
    diurnal = 0.5 * (1.0 + np.cos(2.0 * np.pi * (hours - 14.0 - phase_shift) / 24.0))
    workload = _ar1_process(n, phi=0.96, sigma=0.045, rng=rng)

    base_req = 420.0 + instance_idx * 45.0
    load_multiplier = (0.55 + 0.75 * diurnal) * np.exp(np.clip(workload, -0.45, 0.45))
    request_count = np.round(
        np.clip(base_req * load_multiplier + rng.normal(0.0, 18.0, size=n), 25.0, None)
    ).astype(np.int64)

    req_norm = (request_count - base_req * 0.55) / (base_req * 0.85)
    base_cpu = 22.0 + instance_idx * 2.5
    cpu = np.clip(
        base_cpu + 32.0 * req_norm + _ar1_process(n, 0.85, 1.4, rng) + rng.normal(0.0, 2.0, size=n),
        5.0,
        82.0,
    )

    # Slow sawtooth GC / cache cycle plus workload-driven memory demand
    gc_cycle = 4.5 * ((np.arange(n) % 360) / 360.0)
    base_mem = 40.0 + instance_idx * 2.2
    memory = np.clip(
        base_mem + 0.35 * (cpu - base_cpu) + gc_cycle + rng.normal(0.0, 1.4, size=n),
        18.0,
        80.0,
    )

    # Gradual disk growth with periodic log rotation cleanup every 2880 steps (~48h)
    rotation_period = 2880
    disk_growth = 14.0 * (((np.arange(n) + instance_idx * 400) % rotation_period) / rotation_period)
    base_disk = 34.0 + instance_idx * 3.0
    disk = np.clip(
        base_disk + disk_growth + 0.002 * req_norm + rng.normal(0.0, 0.35, size=n),
        15.0,
        75.0,
    )

    net_in = np.clip(
        8.0 + 0.065 * request_count + rng.normal(0.0, 2.5, size=n),
        1.0,
        None,
    )
    net_out = np.clip(
        1.32 * net_in + rng.normal(0.0, 3.0, size=n),
        1.5,
        None,
    )

    latency = np.clip(
        22.0
        + 0.35 * np.power(np.maximum(0.0, cpu - 40.0), 1.3)
        + 0.018 * request_count
        + rng.normal(0.0, 3.5, size=n),
        8.0,
        140.0,
    )

    error_rate = np.clip(
        0.18 + 0.015 * np.maximum(0.0, cpu - 58.0) + rng.exponential(0.08, size=n),
        0.0,
        2.2,
    )

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "instance_id": instance_id,
            "cpu_utilization_pct": np.round(cpu, 3),
            "memory_utilization_pct": np.round(memory, 3),
            "disk_utilization_pct": np.round(disk, 3),
            "network_in_mbps": np.round(net_in, 3),
            "network_out_mbps": np.round(net_out, 3),
            "response_latency_ms": np.round(latency, 3),
            "error_rate_pct": np.round(error_rate, 3),
            "request_count": request_count,
            "anomaly_label": np.zeros(n, dtype=np.int64),
            "anomaly_type": "normal",
            "incident_id": pd.Series([None] * n, dtype="object"),
        }
    )


def _partition_budget(total: int, min_len: int, max_len: int, rng: np.random.Generator) -> list[int]:
    """Partition an integer anomaly-count budget into realistic incident durations."""
    if total <= 0:
        return []
    if total <= max_len:
        return [total]

    durations: list[int] = []
    remaining = total
    while remaining > 0:
        if remaining <= max_len:
            if remaining < min_len and durations:
                durations[-1] += remaining
                remaining = 0
            else:
                durations.append(remaining)
                remaining = 0
        else:
            upper = min(max_len, remaining - min_len)
            if upper <= min_len:
                durations.append(remaining)
                remaining = 0
            else:
                dur = int(rng.integers(min_len, upper + 1))
                durations.append(dur)
                remaining -= dur
    return durations


def _plan_incidents(config: DatasetConfig, rng: np.random.Generator) -> list[_IncidentSpec]:
    """Plan non-overlapping temporal incidents strictly inside split boundaries."""
    t_len = config.records_per_instance
    train_end = int(round(t_len * config.train_ratio))
    val_end = int(round(t_len * (config.train_ratio + config.val_ratio)))

    split_windows = [
        ("train", 0, train_end),
        ("val", train_end, val_end),
        ("test", val_end, t_len),
    ]

    total_anom = int(round(config.total_records * config.anomaly_ratio))
    split_ratios = [config.train_ratio, config.val_ratio, config.test_ratio]
    split_budgets = [int(round(total_anom * r)) for r in split_ratios]
    split_budgets[0] += total_anom - sum(split_budgets)

    occupied: dict[int, list[tuple[int, int]]] = {i: [] for i in range(config.num_instances)}
    specs: list[_IncidentSpec] = []
    incident_counter = 1

    for (_, win_start, win_end), split_budget in zip(split_windows, split_budgets):
        win_len = win_end - win_start
        margin = max(5, min(25, win_len // 30))
        cooldown = max(5, min(20, win_len // 40))

        base_per_scen = split_budget // len(ANOMALY_SCENARIOS)
        rem = split_budget % len(ANOMALY_SCENARIOS)

        for scen_idx, scenario in enumerate(ANOMALY_SCENARIOS):
            scen_budget = base_per_scen + (1 if scen_idx < rem else 0)
            min_dur = max(5, min(40, max(5, win_len // 20)))
            max_dur = max(min_dur + 1, min(90, max(12, win_len // 6)))
            durations = _partition_budget(scen_budget, min_dur, max_dur, rng)

            for dur in durations:
                placed = False
                instance_order = rng.permutation(config.num_instances)
                for inst_idx_np in instance_order:
                    inst_idx = int(inst_idx_np)
                    low = win_start + margin
                    high = win_end - margin - dur
                    if high <= low:
                        continue
                    for _ in range(250):
                        start = int(rng.integers(low, high + 1))
                        end = start + dur
                        if all(
                            end + cooldown <= occ_s or start >= occ_e + cooldown
                            for occ_s, occ_e in occupied[inst_idx]
                        ):
                            occupied[inst_idx].append((start, end))
                            specs.append(
                                _IncidentSpec(
                                    instance_idx=inst_idx,
                                    start=start,
                                    end=end,
                                    scenario=scenario,
                                    incident_id=f"INC-{incident_counter:04d}",
                                )
                            )
                            incident_counter += 1
                            placed = True
                            break
                    if placed:
                        break
                if not placed:
                    raise RuntimeError(
                        f"Could not place incident of duration {dur} for {scenario} in [{win_start}, {win_end})."
                    )

    return specs


def _apply_incident(df: pd.DataFrame, spec: _IncidentSpec, rng: np.random.Generator) -> None:
    """Inject one of the five temporal anomaly scenarios in-place on an instance DataFrame."""
    idx = slice(spec.start, spec.end - 1)  # pandas .loc slice is inclusive
    n = spec.end - spec.start
    progress = np.linspace(0.0, 1.0, n)
    # Smooth ramp up and slight tail persistence
    envelope = np.clip(np.sin(np.minimum(progress * 2.5, 1.0) * (np.pi / 2.0)), 0.15, 1.0)

    cpu = df.loc[idx, "cpu_utilization_pct"].to_numpy(dtype=np.float64)
    mem = df.loc[idx, "memory_utilization_pct"].to_numpy(dtype=np.float64)
    disk = df.loc[idx, "disk_utilization_pct"].to_numpy(dtype=np.float64)
    net_in = df.loc[idx, "network_in_mbps"].to_numpy(dtype=np.float64)
    net_out = df.loc[idx, "network_out_mbps"].to_numpy(dtype=np.float64)
    lat = df.loc[idx, "response_latency_ms"].to_numpy(dtype=np.float64)
    err = df.loc[idx, "error_rate_pct"].to_numpy(dtype=np.float64)
    reqs = df.loc[idx, "request_count"].to_numpy(dtype=np.float64)

    if spec.scenario == "cpu_saturation":
        target_cpu = 92.0 + rng.uniform(2.0, 7.0, size=n)
        cpu = cpu + (target_cpu - cpu) * envelope
        lat = lat + (140.0 + 180.0 * envelope) + rng.normal(0.0, 12.0, size=n)
        err = err + (1.8 + 4.2 * envelope) + rng.normal(0.0, 0.4, size=n)
        reqs = reqs * (1.0 - 0.12 * envelope)

    elif spec.scenario == "memory_leak":
        # Monotonic climb toward memory exhaustion plus late GC thrashing
        leak_target = 93.0 + rng.uniform(1.0, 6.5, size=n)
        ramp = 0.20 + 0.80 * progress
        mem = np.maximum(mem, mem + (leak_target - mem) * ramp)
        late_pressure = np.maximum(0.0, (progress - 0.55) / 0.45)
        cpu = cpu + 22.0 * late_pressure + rng.normal(0.0, 2.0, size=n)
        lat = lat + 190.0 * late_pressure + rng.normal(0.0, 10.0, size=n)
        err = err + 3.2 * late_pressure + rng.normal(0.0, 0.3, size=n)

    elif spec.scenario == "disk_exhaustion":
        target_disk = 91.0 + rng.uniform(2.0, 8.0, size=n)
        disk = np.maximum(disk, disk + (target_disk - disk) * (0.35 + 0.65 * progress))
        lat = lat + (110.0 + 160.0 * progress) + rng.normal(0.0, 10.0, size=n)
        err = err + (2.2 + 5.8 * progress) + rng.normal(0.0, 0.5, size=n)

    elif spec.scenario == "network_congestion":
        surge = 2.8 + 1.6 * envelope
        net_in = net_in * surge + rng.uniform(35.0, 70.0, size=n) * envelope
        net_out = net_out * surge + rng.uniform(50.0, 95.0, size=n) * envelope
        lat = lat + (220.0 + 240.0 * envelope) + rng.normal(0.0, 18.0, size=n)
        err = err + (4.0 + 7.5 * envelope) + rng.normal(0.0, 0.6, size=n)

    elif spec.scenario == "application_degradation":
        # Resource metrics stay relatively normal while latency and errors spike sharply
        cpu = cpu + rng.uniform(1.0, 5.0, size=n) * envelope
        lat = lat + (420.0 + 480.0 * envelope) + rng.normal(0.0, 35.0, size=n)
        err = err + (10.0 + 16.0 * envelope) + rng.normal(0.0, 1.5, size=n)
        reqs = reqs * (1.0 - 0.30 * envelope)

    else:
        raise ValueError(f"Unknown anomaly scenario: {spec.scenario}")

    df.loc[idx, "cpu_utilization_pct"] = np.round(np.clip(cpu, 0.0, 100.0), 3)
    df.loc[idx, "memory_utilization_pct"] = np.round(np.clip(mem, 0.0, 100.0), 3)
    df.loc[idx, "disk_utilization_pct"] = np.round(np.clip(disk, 0.0, 100.0), 3)
    df.loc[idx, "network_in_mbps"] = np.round(np.clip(net_in, 0.0, None), 3)
    df.loc[idx, "network_out_mbps"] = np.round(np.clip(net_out, 0.0, None), 3)
    df.loc[idx, "response_latency_ms"] = np.round(np.clip(lat, 0.0, None), 3)
    df.loc[idx, "error_rate_pct"] = np.round(np.clip(err, 0.0, 100.0), 3)
    df.loc[idx, "request_count"] = np.round(np.clip(reqs, 0.0, None)).astype(np.int64)
    df.loc[idx, "anomaly_label"] = 1
    df.loc[idx, "anomaly_type"] = spec.scenario
    df.loc[idx, "incident_id"] = spec.incident_id


def generate_synthetic_telemetry(config: DatasetConfig | None = None) -> pd.DataFrame:
    """Generate a reproducible synthetic multi-instance EC2 telemetry dataset."""
    cfg = config or DatasetConfig()
    rng = np.random.default_rng(cfg.random_seed)

    timestamps = pd.date_range(
        start=cfg.start_timestamp_utc,
        periods=cfg.records_per_instance,
        freq=cfg.freq,
        tz="UTC",
    )
    instance_ids = [f"i-0cs{idx + 1:014d}" for idx in range(cfg.num_instances)]

    per_instance_frames = [
        _simulate_normal_instance(timestamps, idx, inst_id, rng)
        for idx, inst_id in enumerate(instance_ids)
    ]

    incidents = _plan_incidents(cfg, rng)
    for spec in incidents:
        _apply_incident(per_instance_frames[spec.instance_idx], spec, rng)

    combined = pd.concat(per_instance_frames, ignore_index=True)
    combined = combined.sort_values(["timestamp", "instance_id"]).reset_index(drop=True)
    return combined[list(ALL_COLUMNS)]

