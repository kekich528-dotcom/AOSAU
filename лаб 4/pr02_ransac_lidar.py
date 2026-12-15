"""ПР-2. Аппроксимация данных лидара методом RANSAC."""
import argparse
import csv
from pathlib import Path

import numpy as np


DATASETS = {
    "manual": np.array([(100, 100), (200, 160), (300, 190), (400, 270), (500, 310),
                        (600, 340), (700, 420), (150, 100), (370, 320), (600, 450)], dtype=float),
    "more_outliers": np.array([(100, 100), (200, 160), (300, 190), (400, 270),
                               (500, 310), (600, 340), (700, 420), (100, 380),
                               (230, 500), (480, 80), (650, 200), (740, 500)], dtype=float),
    "vertical": np.array([(400, 90), (397, 140), (405, 215), (402, 280), (399, 350),
                          (405, 450), (400, 490), (120, 110), (650, 180), (160, 420)], dtype=float),
}
LABELS = ["Из методички", "С добавленными выбросами", "Вертикальная прямая"]
THRESHOLDS = (25, 50, 100)
OUT = Path(__file__).resolve().parents[1] / "results" / "pr02"


def support_line(first, second):
    """Коэффициенты ax + by + c = 0 с нормой вектора (a, b), равной единице."""
    dx, dy = second - first
    norm = np.hypot(dx, dy)
    if norm <= 1e-12:
        return None
    normal = np.array([-dy, dx]) / norm
    return np.r_[normal, -normal @ first]


def evaluate_line(points, line, threshold):
    distances = np.abs(points @ line[:2] + line[2])
    mask = distances <= threshold
    rmse = np.sqrt(np.mean(distances[mask]**2)) if mask.any() else np.inf
    return (int(mask.sum()), -float(rmse)), mask, float(np.sqrt(np.mean(distances**2)))


def fit_ransac(points, threshold, trials=160, seed=42):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(trials):
        first, second = rng.choice(len(points), 2, replace=False)
        line = support_line(points[first], points[second])
        if line is None:
            continue
        score, mask, rmse_all = evaluate_line(points, line, threshold)
        if best is None or score > best[0]:
            best = score, line, mask, rmse_all
    if best is None:
        raise ValueError("Нужны хотя бы две различные точки.")

    # Повторная подгонка по инлайерам ортогональным МНК.
    inliers = points[best[2]]
    center = inliers.mean(axis=0)
    _, _, directions = np.linalg.svd(inliers - center, full_matrices=False)
    normal = directions[-1]
    refined = np.r_[normal, -normal @ center]
    score, mask, rmse_all = evaluate_line(points, refined, threshold)
    if score >= best[0]:
        best = score, refined, mask, rmse_all
    return best


def export_comparison(seed):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "threshold_comparison.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["dataset", "threshold_px", "inliers", "total", "rmse_inliers_px", "rmse_all_px"])
        for name, points in DATASETS.items():
            for threshold in THRESHOLDS:
                (count, neg_rmse), _, _, rmse_all = fit_ransac(points, threshold, seed=seed)
                writer.writerow([name, threshold, count, len(points), -neg_rmse, rmse_all])
                print(f"{name:15} thr={threshold:3}   inliers={count:2}/{len(points):2}"
                      f"   RMSE(in)={-neg_rmse:6.2f} px   RMSE(all)={rmse_all:6.2f} px")


def draw_model(screen, line, threshold):
    import pygame

    center = -line[2] * line[:2]
    tangent = np.array([-line[1], line[0]])
    for offset in (-threshold, threshold, 0):
        point = center + offset * line[:2]
        clipped = screen.get_rect().clipline(tuple(point - 1500 * tangent), tuple(point + 1500 * tangent))
        if clipped:
            color = (25, 121, 93) if offset == 0 else (146, 200, 181)
            pygame.draw.line(screen, color, *clipped, 3 if offset == 0 else 1)


def run_window(seed):
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((860, 590))
    pygame.display.set_caption("ПР-2 · RANSAC")
    font = pygame.font.SysFont("arial", 19)
    clock = pygame.time.Clock()
    datasets = list(DATASETS.values())
    dataset_index = 0
    threshold = 50
    result = fit_ransac(datasets[dataset_index], threshold, seed=seed)
    active = True
    while active:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                active = False
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                active = False
            elif event.key == pygame.K_s:
                filename = f"ransac_{list(DATASETS)[dataset_index]}_{threshold}.png"
                pygame.image.save(screen, str(OUT / filename))
            else:
                if event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    threshold = THRESHOLDS[event.key - pygame.K_1]
                elif event.key == pygame.K_TAB:
                    dataset_index = (dataset_index + 1) % len(datasets)
                elif event.key == pygame.K_r:
                    seed += 1
                else:
                    continue
                result = fit_ransac(datasets[dataset_index], threshold, seed=seed)

        (count, neg_rmse), line, mask, rmse_all = result
        screen.fill((248, 249, 252))
        draw_model(screen, line, threshold)
        for point, inlier in zip(datasets[dataset_index], mask):
            pygame.draw.circle(screen, (35, 91, 154) if inlier else (208, 65, 53), tuple(point), 6)
        for y, text in (
            (12, f"{LABELS[dataset_index]}   Порог {threshold} пикс   Инлайеры {count}/{len(mask)}"),
            (38, f"RMSE инлайеров {-neg_rmse:.2f} пикс   RMSE всех точек {rmse_all:.2f} пикс"),
            (550, "1/2/3 — порог   Tab — набор   R — новая выборка   S — снимок   Esc — выход"),
        ):
            screen.blit(font.render(text, True, (35, 41, 52)), (14, y))
        pygame.display.flip()
        clock.tick(45)
    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true", help="только расчёт и CSV")
    args = parser.parse_args()
    export_comparison(args.seed)
    if not args.headless:
        run_window(args.seed)
