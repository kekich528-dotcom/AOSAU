"""ПР-1. Градиентный спуск для аппроксимации показаний лидара."""
import argparse
import csv
from pathlib import Path

import numpy as np


POINTS = np.array([(200, 200), (250, 260), (300, 300),
                   (350, 360), (400, 420), (450, 490)], dtype=float)
X_MEAN = POINTS[:, 0].mean()
X_SCALE = POINTS[:, 0].std()
X = (POINTS[:, 0] - X_MEAN) / X_SCALE
Y = POINTS[:, 1]
LEARNING_RATE = 0.08
STEPS = 300
OUT = Path(__file__).resolve().parents[1] / "results" / "pr01"


def initial_parameters():
    return np.array([0.7 * X_SCALE, 0.7 * X_MEAN + 100.0])


def line_parameters(parameters):
    slope = parameters[0] / X_SCALE
    return slope, parameters[1] - slope * X_MEAN


def loss_and_gradient(parameters, orthogonal):
    """Функция потерь и ее производные по масштабированным параметрам a, c."""
    a, c = parameters
    residual = a * X + c - Y
    mse = np.mean(residual**2)
    gradient = 2 * np.array([np.mean(residual * X), np.mean(residual)])
    if not orthogonal:
        return mse, gradient
    k = a / X_SCALE
    denominator = 1 + k**2
    gradient /= denominator
    gradient[0] -= mse * 2 * k / (X_SCALE * denominator**2)
    return mse / denominator, gradient


def descent_step(parameters, orthogonal):
    _, gradient = loss_and_gradient(parameters, orthogonal)
    parameters -= LEARNING_RATE * gradient


def export_results():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "convergence.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["method", "iteration", "k", "b", "mse_px2"])
        for orthogonal in (False, True):
            method = "orthogonal" if orthogonal else "vertical"
            parameters = initial_parameters()
            for step in range(STEPS + 1):
                k, b = line_parameters(parameters)
                loss, _ = loss_and_gradient(parameters, orthogonal)
                writer.writerow([method, step, k, b, loss])
                if step < STEPS:
                    descent_step(parameters, orthogonal)
            print(f"{method}: k={k:.6f}, b={b:.6f}, MSE={loss:.4f} px²")
    print(f"CSV: {OUT / 'convergence.csv'}")


def run_window():
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((840, 620))
    pygame.display.set_caption("ПР-1 · Градиентный спуск")
    font = pygame.font.SysFont("arial", 19)
    clock = pygame.time.Clock()
    colors = [(20, 118, 88), (74, 82, 178)]
    labels = ["Вертикальная ошибка", "Ортогональная ошибка"]
    mode = 3
    step = 0
    parameters = [initial_parameters(), initial_parameters()]

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                pygame.quit()
                return
            if event.type != pygame.KEYDOWN:
                continue
            if event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                mode = event.key - pygame.K_0
            elif event.key == pygame.K_r:
                step = 0
                parameters = [initial_parameters(), initial_parameters()]
            elif event.key == pygame.K_s:
                pygame.image.save(screen, str(OUT / "lidar_fit.png"))

        if step < STEPS:
            for index, value in enumerate(parameters):
                descent_step(value, bool(index))
            step += 1

        screen.fill((248, 249, 252))
        for point in POINTS:
            pygame.draw.circle(screen, (33, 39, 50), tuple(point), 5)
        for index, value in enumerate(parameters):
            if mode not in (index + 1, 3):
                continue
            k, b = line_parameters(value)
            pygame.draw.line(screen, colors[index], (0, b), (840, k * 840 + b), 2)
            loss, _ = loss_and_gradient(value, bool(index))
            text = f"{labels[index]}   k={k:.4f}   b={b:.2f}   MSE={loss:.2f} пикс²"
            screen.blit(font.render(text, True, colors[index]), (14, 14 + index * 24))
        hint = f"Шаг {step}/{STEPS}   1/2/3 — режим   R — заново   S — снимок   Esc — выход"
        screen.blit(font.render(hint, True, (40, 45, 54)), (14, 584))
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="только расчёт и CSV")
    args = parser.parse_args()
    export_results()
    if not args.headless:
        run_window()
