"""ПР-3. Лучшее и худшее назначения роботов полным перебором."""
import argparse
import csv
from itertools import permutations
from math import dist
import os
from pathlib import Path
from time import perf_counter


SCENES = {
    "3x4": ([(90, 150), (180, 160), (130, 170)],
            [(70, 310), (170, 370), (270, 290), (190, 350)]),
    "5x10": ([(65, 138), (150, 112), (215, 164), (320, 130), (410, 174)],
             [(63, 326), (156, 372), (267, 327), (353, 398), (426, 290),
              (110, 475), (201, 446), (261, 233), (370, 465), (442, 438)]),
}
OUT = Path(__file__).resolve().parents[1] / "results" / "pr03"


def solve_assignments(robots, goals):
    """Перебирает инъективные назначения и вычисляет оба экстремума за один проход."""
    costs = [[dist(robot, goal) for goal in goals] for robot in robots]
    if not robots or len(robots) > len(goals):
        raise ValueError("Целей должно хватать для назначения каждому роботу.")
    best_cost, worst_cost = float("inf"), -float("inf")
    count = 0
    start = perf_counter()
    for assignment in permutations(range(len(goals)), len(robots)):
        cost = sum(costs[row][col] for row, col in enumerate(assignment))
        if cost < best_cost:
            best_cost, best = cost, assignment
        if cost > worst_cost:
            worst_cost, worst = cost, assignment
        count += 1
    elapsed = perf_counter() - start
    return costs, (best, best_cost), (worst, worst_cost), count, elapsed


def draw_scene(surface, name, robots, goals, result, mode, font, small_font):
    import pygame

    costs, best, worst, count, elapsed = result
    assignment, total = best if mode == "best" else worst
    accent = (25, 117, 86) if mode == "best" else (182, 63, 52)
    surface.fill((249, 250, 252))
    pygame.draw.rect(surface, (224, 228, 235), (17, 74, 450, 435), 1)
    for row, col in enumerate(assignment):
        pygame.draw.line(surface, accent, robots[row], goals[col], 2)
    for points, prefix, color in ((robots, "R", (39, 101, 173)), (goals, "T", (212, 119, 30))):
        for index, point in enumerate(points, 1):
            pygame.draw.circle(surface, color, point, 7)
            surface.blit(small_font.render(f"{prefix}{index}", True, color), (point[0] + 8, point[1] - 14))

    heading = "Лучшее назначение" if mode == "best" else "Худшее назначение"
    surface.blit(font.render(f"{name}   {heading}   L={total:.2f} пикс", True, accent), (20, 19))
    surface.blit(small_font.render(f"Перебрано {count:,} вариантов за {elapsed:.6f} с", True, (38, 42, 52)), (20, 47))
    black = (42, 49, 61)
    surface.blit(font.render("Матрица расстояний, пикс", True, black), (495, 82))
    x0, y0, cw, ch = 534, 139, 50, 37
    for col in range(len(goals)):
        surface.blit(small_font.render(f"T{col + 1}", True, black), (x0 + col * cw + 10, y0 - 20))
    for row, distances in enumerate(costs):
        surface.blit(small_font.render(f"R{row + 1}", True, black), (502, y0 + row * ch + 10))
        for col, value in enumerate(distances):
            rect = pygame.Rect(x0 + col * cw, y0 + row * ch, cw, ch)
            if assignment[row] == col:
                pygame.draw.rect(surface, (218, 237, 228) if mode == "best" else (248, 219, 217), rect)
            pygame.draw.rect(surface, (216, 222, 230), rect, 1)
            surface.blit(small_font.render(f"{value:.0f}", True, black), (rect.x + 8, rect.y + 10))
    hint = "1/2 — размер задачи    B — лучшее    W — худшее    S — снимок    Esc — выход"
    surface.blit(font.render(hint, True, black), (20, 542))


def export_table(results):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "assignment_comparison.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["scene", "mode", "assignment_R_to_T", "cost_px", "candidates", "seconds"])
        for name, (_, best, worst, count, elapsed) in results.items():
            for mode, (assignment, cost) in (("best", best), ("worst", worst)):
                mapping = ", ".join(f"R{i}->T{j+1}" for i, j in enumerate(assignment, 1))
                writer.writerow([name, mode, mapping, cost, count, elapsed])
                print(f"{name} {mode:5} {mapping}   L={cost:.2f} px   n={count}   {elapsed:.6f} s")


def run(headless, csv_only):
    results = {name: solve_assignments(*scene) for name, scene in SCENES.items()}
    export_table(results)
    if csv_only:
        return
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    pygame.init()
    font = pygame.font.SysFont("arial", 19)
    small_font = pygame.font.SysFont("arial", 15)
    offscreen = pygame.Surface((1055, 578))
    for mode in ("best", "worst"):
        draw_scene(offscreen, "5x10", *SCENES["5x10"], results["5x10"], mode, font, small_font)
        pygame.image.save(offscreen, str(OUT / f"5x10_{mode}.png"))
    if headless:
        pygame.quit()
        return

    screen = pygame.display.set_mode(offscreen.get_size())
    pygame.display.set_caption("ПР-3 · Назначения полным перебором")
    clock = pygame.time.Clock()
    name, mode = "3x4", "best"
    active = True
    while active:
        draw_scene(screen, name, *SCENES[name], results[name], mode, font, small_font)
        pygame.display.flip()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                active = False
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                active = False
            elif event.key in (pygame.K_1, pygame.K_2):
                name = "3x4" if event.key == pygame.K_1 else "5x10"
            elif event.key in (pygame.K_b, pygame.K_w):
                mode = "best" if event.key == pygame.K_b else "worst"
            elif event.key == pygame.K_s:
                pygame.image.save(screen, str(OUT / f"{name}_{mode}.png"))
        clock.tick(30)
    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="снимки и CSV без окна")
    parser.add_argument("--csv-only", action="store_true", help="только расчёт и CSV")
    args = parser.parse_args()
    run(args.headless, args.csv_only)
