"""GitHub pr6_bayes_localization. Две учебные версии дискретной локализации."""
import argparse
import csv
from pathlib import Path

import numpy as np


CELLS = 20
CONFIGS = {"main": ((7, 14, 17), 20), "v2": ((4, 12, 17), 10)}
OUT = Path(__file__).resolve().parents[1] / "results" / "git02"


def normalize(values):
    total = values.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Невозможно нормировать массив вероятностей.")
    return values / total


def normalize_log(log_weights):
    shifted = log_weights - log_weights.max()
    return shifted - np.log(np.exp(shifted).sum())


def run_variant(variant, speed=1):
    """Сохраняет правила измерения и сдвига, заданные в исходниках GitHub."""
    landmarks, steps = CONFIGS[variant]
    cells = np.arange(CELLS)
    offsets = cells[:, None] - np.array(landmarks)
    sensor_weights = np.exp(-0.5 * offsets**2).sum(axis=1)
    source_cells = np.clip(cells - speed, 0, CELLS - 1)
    belief = np.full(CELLS, 1 / CELLS)
    log_belief = np.log(belief)
    log_sensor = np.log(sensor_weights)
    actual = 0
    history = []
    for step in range(steps):
        if variant == "main":
            actual_before = actual
            sensed_landmark = actual in landmarks
            sensed = normalize(belief * sensor_weights) if sensed_landmark else belief.copy()
            actual = min(actual + speed, CELLS - 1)
            moved = normalize(sensed[source_cells])
            actual_after = actual
        else:
            actual_before = actual_after = None
            sensed_landmark = None
            # Суммы логарифмов дают те же веса и исключают потерю малых вероятностей.
            log_sensed = normalize_log(log_belief + log_sensor)
            log_belief = normalize_log(log_sensed + log_sensed[source_cells])
            sensed, moved = np.exp(log_sensed), np.exp(log_belief)
        history.append((step, sensed_landmark, actual_before, actual_after, sensed, moved))
        belief = moved
    return history


def export_variant(variant, history, speed, render):
    folder = OUT / variant
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "belief.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["step", "stage", "landmark_detected", "true_cell", "map_cell",
                         *[f"p_cell_{cell}" for cell in range(CELLS)]])
        for step, seen, before, after, sensed, moved in history:
            writer.writerow([step, "sense", seen, before, np.argmax(sensed), *sensed])
            writer.writerow([step, "move", seen, after, np.argmax(moved), *moved])
            print(f"{variant:4} шаг={step:2}  MAP после измерения={np.argmax(sensed):2}"
                  f"  MAP после движения={np.argmax(moved):2}")
    if not render:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for step, _, before, after, sensed, moved in history:
        for suffix, title, actual, belief in (
            ("a", "После измерения", before, sensed),
            ("b", "После движения", after, moved),
        ):
            fig, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
            ax.stairs(belief, np.arange(CELLS + 1) - 0.5, color="#226c9f", linewidth=2, label="Вероятность")
            if actual is not None:
                ax.axvline(actual, color="#be5439", linestyle="--", label="Истинная ячейка")
            for landmark in CONFIGS[variant][0]:
                ax.axvline(landmark, color="#568876", alpha=0.28)
            ax.set(xlabel="Ячейка", ylabel="Вероятность", xlim=(-0.5, CELLS - 0.5), ylim=(0, 1.03),
                   title=f"{variant}, шаг {step}, v={speed} яч./шаг. {title}")
            ax.legend()
            fig.savefig(folder / f"{step}{suffix}.png", dpi=120)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("main", "v2", "both"), default="both")
    parser.add_argument("--speed", choices=(1, 2, 3), type=int, default=1)
    parser.add_argument("--csv-only", action="store_true", help="только расчёт и CSV")
    args = parser.parse_args()
    variants = CONFIGS.keys() if args.variant == "both" else (args.variant,)
    for name in variants:
        export_variant(name, run_variant(name, args.speed), args.speed, render=not args.csv_only)
    print(f"Результаты: {OUT}")
