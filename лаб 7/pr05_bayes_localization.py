"""ПР-5. Локализация в 20 ячейках и сравнение скоростей 1, 2, 3."""
import argparse
import csv
from pathlib import Path

import numpy as np


CELLS = 20
LANDMARKS = np.array([4, 9, 17])
SPEEDS = (1, 2, 3)
SIGMA = 1.0
STEPS = 12
OUT = Path(__file__).resolve().parents[1] / "results" / "pr05"


def normalize(weights):
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Вес распределения должен быть положительным и конечным.")
    return weights / total


def normalize_log(log_weights):
    shifted = log_weights - log_weights.max()
    return shifted - np.log(np.exp(shifted).sum())


def predict(belief, speed):
    """Переносит вероятность каждой исходной ячейки в ячейку назначения."""
    destinations = np.minimum(np.arange(CELLS) + speed, CELLS - 1)
    return np.bincount(destinations, weights=belief, minlength=CELLS)


def sensor_models():
    offset = np.arange(CELLS)[:, None] - LANDMARKS
    profiles = np.exp(-0.5 * (offset / SIGMA)**2)
    # Допущение эксперимента: бинарный датчик с вероятностями пропуска и ложной тревоги.
    probability_seen = 0.02 + 0.96 * profiles.max(axis=1)
    return probability_seen, profiles.sum(axis=1)


def simulate(speed, rng, initial_cell=0):
    probability_seen, manual_weights = sensor_models()
    belief = np.full(CELLS, 1 / CELLS)
    log_manual = np.log(belief)
    log_manual_weights = np.log(manual_weights)
    sources = np.clip(np.arange(CELLS) - speed, 0, CELLS - 1)
    actual = initial_cell
    history = []
    for _ in range(STEPS):
        seen = rng.random() < probability_seen[actual]
        likelihood = probability_seen if seen else 1 - probability_seen
        corrected = normalize(belief * likelihood)
        log_corrected_manual = normalize_log(log_manual + log_manual_weights)
        predicted = predict(corrected, speed)

        # Умножение из методички вычисляется через сумму логарифмов.
        log_manual = normalize_log(log_corrected_manual + log_corrected_manual[sources])
        history.append((actual, seen, corrected, predicted, np.exp(log_corrected_manual), np.exp(log_manual)))
        belief = predicted
        actual = min(actual + speed, CELLS - 1)
    return history


def score_histories(histories, belief_index):
    squared_errors = []
    exact_matches = []
    for history in histories:
        for record in history:
            actual = record[0]
            estimate = int(np.argmax(record[belief_index]))
            squared_errors.append((estimate - actual)**2)
            exact_matches.append(estimate == actual)
    return float(np.sqrt(np.mean(squared_errors))), float(np.mean(exact_matches))


def prepare_results(seed, trials):
    OUT.mkdir(parents=True, exist_ok=True)
    examples = {}
    with (OUT / "speed_comparison.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["speed_cells_per_step", "model", "trials", "steps_per_trial",
                         "rmse_cells", "exact_match_fraction"])
        for speed in SPEEDS:
            rng = np.random.default_rng(seed)
            starts = rng.integers(0, 7, size=trials)
            histories = [simulate(speed, rng, int(start)) for start in starts]
            examples[speed] = simulate(speed, np.random.default_rng(seed))
            for name, belief_index in (("bayes", 2), ("manual_heuristic", 4)):
                rmse, accuracy = score_histories(histories, belief_index)
                writer.writerow([speed, name, trials, STEPS, rmse, accuracy])
                print(f"speed={speed} {name:16} RMSE={rmse:5.2f} яч.   точных оценок={accuracy:.1%}")
    return examples


def render_plots(examples, show):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = np.arange(CELLS)
    timeline = np.arange(STEPS)
    for speed, history in examples.items():
        fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
        actual, seen, corrected, predicted, manual_corrected, manual_predicted = history[3]
        next_actual = min(actual + speed, CELLS - 1)
        for ax, posterior, heuristic, reference, title in (
            (axes[0, 0], corrected, manual_corrected, actual, "После измерения, шаг 4"),
            (axes[0, 1], predicted, manual_predicted, next_actual, "После перемещения, шаг 4"),
        ):
            ax.stairs(posterior, np.arange(CELLS + 1) - 0.5, label="Байесовский фильтр", linewidth=2)
            ax.stairs(heuristic, np.arange(CELLS + 1) - 0.5, label="Схема методички", linewidth=1.5)
            ax.axvline(reference, color="#bd5741", linestyle="--", label="Истинная ячейка")
            ax.set(xlabel="Ячейка", ylabel="Вероятность", title=title, xlim=(-0.5, CELLS - 0.5))
            ax.legend(fontsize=8)
        axes[1, 0].plot(timeline, [item[0] for item in history], "o-", label="Истинная ячейка")
        axes[1, 0].plot(timeline, [np.argmax(item[2]) for item in history], "s--", label="Оценка MAP")
        axes[1, 0].set(xlabel="Шаг", ylabel="Ячейка", title="Траектория и оценка положения")
        axes[1, 0].legend(fontsize=8)
        likelihood, _ = sensor_models()
        axes[1, 1].plot(cells, likelihood, color="#6a5a9c")
        axes[1, 1].scatter(LANDMARKS, likelihood[LANDMARKS], label="Ориентиры")
        axes[1, 1].set(xlabel="Ячейка", ylabel="P(обнаружение | ячейка)", ylim=(0, 1.03),
                       title="Модель бинарного датчика")
        axes[1, 1].legend(fontsize=8)
        fig.suptitle(f"ПР-5. Скорость {speed} яч./шаг. Обнаружение на шаге 4: {'да' if seen else 'нет'}")
        fig.savefig(OUT / f"speed_{speed}.png", dpi=150)
        if not show:
            plt.close(fig)
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--headless", action="store_true", help="сохранить графики без окон")
    parser.add_argument("--csv-only", action="store_true", help="только расчёт и CSV")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials должен быть положительным")
    histories = prepare_results(args.seed, args.trials)
    if not args.csv_only:
        render_plots(histories, show=not args.headless)
