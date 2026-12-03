"""Compare distance estimators on synthetic bounding-box measurements."""

import argparse
import csv
import json
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path


DT = 0.05
FRAMES = 160
FOCAL_PX = 900.0
ASSUMED_WIDTH_M = 1.8
PIXEL_NOISE_SD = 1.35
PROCESS_NOISE = 4.0  # Continuous white acceleration intensity, m²/s³.
RECOVERY_ERROR_M = 2.0
RECOVERY_FRAMES = 3
RECOVERY_WINDOW = 30
METHODS = ("raw", "hold", "kalman")


@dataclass(frozen=True)
class Scenario:
    name: str
    missing: range = range(0)
    acceleration: float = 0.0
    width_m: float = ASSUMED_WIDTH_M


SCENARIOS = (
    Scenario("steady"),
    Scenario("occlusion", range(58, 85)),
    Scenario("braking", range(58, 85), acceleration=-2.5),
    Scenario("width_bias", width_m=1.55),
)


@dataclass(frozen=True)
class Frame:
    distance_m: float
    width_px: float | None


def measure_sequence(scenario: Scenario, rng: random.Random) -> list[Frame]:
    distance, velocity = rng.uniform(60, 70), rng.uniform(-3.3, -2.4)
    frames = []
    for step in range(FRAMES):
        pixel_width = FOCAL_PX * scenario.width_m / distance + rng.gauss(0, PIXEL_NOISE_SD)
        frames.append(Frame(distance, None if step in scenario.missing else round(pixel_width)))
        acceleration = scenario.acceleration if 55 <= step < 90 else 0.0
        distance += velocity * DT + 0.5 * acceleration * DT**2
        velocity += acceleration * DT
    return frames


def range_observation(width_px: float | None) -> float | None:
    if width_px is None or width_px <= 0:
        return None
    return FOCAL_PX * ASSUMED_WIDTH_M / width_px


def observation_variance(distance_m: float) -> float:
    # Propagate pixel-width noise through z = fW / w and add a range noise floor.
    return (PIXEL_NOISE_SD * distance_m**2 / (FOCAL_PX * ASSUMED_WIDTH_M)) ** 2 + 0.5**2


def estimate(method: str, widths: list[float | None]) -> list[float | None]:
    if method == "raw":
        return [range_observation(width) for width in widths]
    if method == "hold":
        last = None
        estimates = []
        for width in widths:
            observation = range_observation(width)
            if observation is not None:
                last = observation
            estimates.append(last)
        return estimates

    tracker = KalmanTracker()
    return [tracker.step(width) for width in widths]


class KalmanTracker:
    """Constant relative velocity model with range-only observations."""

    def __init__(self) -> None:
        self.distance = None
        self.velocity = 0.0
        self.p00, self.p01, self.p11 = 0.0, 0.0, 25.0

    def step(self, width_px: float | None) -> float | None:
        observation = range_observation(width_px)
        if self.distance is None:
            if observation is None:
                return None
            self.distance = observation
            self.p00 = observation_variance(observation)
            return self.distance

        self.distance += DT * self.velocity
        self.p00 += 2 * DT * self.p01 + DT**2 * self.p11 + PROCESS_NOISE * DT**3 / 3
        self.p01 += DT * self.p11 + PROCESS_NOISE * DT**2 / 2
        self.p11 += PROCESS_NOISE * DT

        if observation is not None:
            variance = observation_variance(observation)
            innovation_variance = self.p00 + variance
            residual = observation - self.distance
            self.distance += self.p00 / innovation_variance * residual
            self.velocity += self.p01 / innovation_variance * residual
            self.p11 -= self.p01**2 / innovation_variance
            self.p01 *= variance / innovation_variance
            self.p00 *= variance / innovation_variance
        return self.distance


def average(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def reacquisition(errors: list[float | None], first_visible: int) -> float | None:
    """Seconds to the start of the first three-frame run within the error threshold."""
    consecutive = 0
    for i in range(first_visible, min(len(errors), first_visible + RECOVERY_WINDOW)):
        error = errors[i]
        consecutive = consecutive + 1 if error is not None and error <= RECOVERY_ERROR_M else 0
        if consecutive == RECOVERY_FRAMES:
            return (i - first_visible - RECOVERY_FRAMES + 1) * DT
    return None


def run_scenario(scenario: Scenario, trials: int, seed: int) -> tuple[dict, list[dict]]:
    # Common random draws keep starting conditions and pixel noise matched across scenarios.
    rng = random.Random(seed)
    sequences = [measure_sequence(scenario, rng) for _ in range(trials)]
    widths = [[frame.width_px for frame in sequence] for sequence in sequences]
    results, example = {}, {}
    for method in METHODS:
        visible, occluded, recoveries = [], [], []
        returned = 0
        for trial, (sequence, inputs) in enumerate(zip(sequences, widths)):
            predictions = estimate(method, inputs)
            if trial == 0:
                example[method] = predictions
            errors = []
            for frame, prediction in zip(sequence, predictions):
                error = None if prediction is None else abs(prediction - frame.distance_m)
                errors.append(error)
                if error is not None:
                    returned += 1
                    (occluded if frame.width_px is None else visible).append(error)
            if scenario.missing:
                recovery = reacquisition(errors, scenario.missing.stop)
                if recovery is not None:
                    recoveries.append(recovery)

        timings = []
        for _ in range(5):
            start = time.perf_counter_ns()
            for inputs in widths:
                estimate(method, inputs)
            timings.append((time.perf_counter_ns() - start) / (1_000 * trials * FRAMES))
        results[method] = {
            "visible_mae_m": average(visible),
            "occluded_mae_m": average(occluded),
            "coverage_pct": 100 * returned / (trials * FRAMES),
            "recovery_success_pct": 100 * len(recoveries) / trials if scenario.missing else None,
            "median_recovery_s": statistics.median(recoveries) if recoveries else None,
            "median_estimator_us_per_frame": statistics.median(timings),
        }

    trace = [
        {
            "scenario": scenario.name,
            "time_s": step * DT,
            "truth_m": frame.distance_m,
            "visible": int(frame.width_px is not None),
            **{method: example[method][step] for method in METHODS},
        }
        for step, frame in enumerate(sequences[0])
    ]
    return results, trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=120, help="Trajectories per scenario")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be at least 1")

    results = {}
    trace = []
    for scenario in SCENARIOS:
        summary, example = run_scenario(scenario, args.trials, args.seed)
        results[scenario.name] = summary
        trace.extend(example)
    report = {
        "seed": args.seed,
        "trials_per_scenario": args.trials,
        "frames_per_trial": FRAMES,
        "frame_interval_s": DT,
        "recovery_threshold_m": RECOVERY_ERROR_M,
        "recovery_consecutive_frames": RECOVERY_FRAMES,
        "recovery_window_s": RECOVERY_WINDOW * DT,
        "scenarios": results,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    demo_data = json.dumps({"report": report, "trace": trace}, separators=(",", ":"))
    (args.out / "demo-data.js").write_text(f"window.benchmarkData = {demo_data};\n", encoding="utf-8")
    with (args.out / "trace.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(trace[0]))
        writer.writeheader()
        writer.writerows(trace)

    for name, methods in results.items():
        print(f"{name:12} visible MAE (m): " + "  ".join(
            f"{method}={metrics['visible_mae_m']:.2f}" for method, metrics in methods.items()
        ))


if __name__ == "__main__":
    main()
