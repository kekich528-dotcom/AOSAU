"""ПР-4. Венгерский алгоритм и пересчёт назначений при перетаскивании."""
import argparse
from math import dist, inf, isfinite
from pathlib import Path


MATRIX = [[12, 8, 14, 10, 24],
          [11, 17, 22, 7, 30],
          [20, 25, 21, 26, 26],
          [11, 17, 18, 15, 8],
          [6, 5, 9, 9, 19]]
ROBOTS = [(105, 163), (190, 135), (288, 162), (386, 128), (468, 171)]
GOALS = [(70, 377), (159, 432), (275, 370), (382, 432), (475, 350)]
OUT = Path(__file__).resolve().parents[1] / "results" / "pr04"


def hungarian(costs):
    """Прямо-двойственная форма венгерского алгоритма, n строк, m >= n столбцов."""
    if not costs or not costs[0]:
        raise ValueError("Матрица затрат пуста.")
    n, m = len(costs), len(costs[0])
    if n > m or any(len(row) != m for row in costs):
        raise ValueError("Нужна прямоугольная матрица с числом целей не меньше числа роботов.")
    if any(not isfinite(value) for row in costs for value in row):
        raise ValueError("Затраты должны быть конечными числами.")

    row_potential = [0.0] * (n + 1)
    col_potential = [0.0] * (m + 1)
    paired_row = [0] * (m + 1)
    previous_col = [0] * (m + 1)
    for row in range(1, n + 1):
        paired_row[0] = row
        current_col = 0
        min_slack = [inf] * (m + 1)
        used = [False] * (m + 1)
        # Строим увеличивающий путь через столбцы с нулевой приведённой стоимостью.
        while True:
            used[current_col] = True
            active_row = paired_row[current_col]
            delta, next_col = inf, 0
            for col in range(1, m + 1):
                if used[col]:
                    continue
                reduced = costs[active_row - 1][col - 1] - row_potential[active_row] - col_potential[col]
                if reduced < min_slack[col]:
                    min_slack[col] = reduced
                    previous_col[col] = current_col
                if min_slack[col] < delta:
                    delta, next_col = min_slack[col], col
            for col in range(m + 1):
                if used[col]:
                    row_potential[paired_row[col]] += delta
                    col_potential[col] -= delta
                else:
                    min_slack[col] -= delta
            current_col = next_col
            if paired_row[current_col] == 0:
                break
        # Переназначаем пары вдоль найденного пути.
        while current_col != 0:
            parent = previous_col[current_col]
            paired_row[current_col] = paired_row[parent]
            current_col = parent

    assignment = [0] * n
    for col in range(1, m + 1):
        if paired_row[col] != 0:
            assignment[paired_row[col] - 1] = col - 1
    return assignment, sum(costs[row][col] for row, col in enumerate(assignment))


def scene_costs(robots, goals):
    return [[dist(robot, goal) for goal in goals] for robot in robots]


def run_window():
    import pygame

    OUT.mkdir(parents=True, exist_ok=True)
    pygame.init()
    screen = pygame.display.set_mode((880, 550))
    pygame.display.set_caption("ПР-4 · Венгерский алгоритм")
    font = pygame.font.SysFont("arial", 19)
    small = pygame.font.SysFont("arial", 16)
    clock = pygame.time.Clock()
    robots, goals = ROBOTS.copy(), GOALS.copy()
    drag = None
    active = True
    while active:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                active = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                candidates = [(dist(event.pos, point), index, points)
                              for points in (robots, goals) for index, point in enumerate(points)]
                distance, index, points = min(candidates, key=lambda candidate: candidate[0])
                if distance <= 18:
                    drag = points, index
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                drag = None
            elif event.type == pygame.MOUSEMOTION and drag is not None:
                points, index = drag
                x, y = event.pos
                points[index] = (max(36, min(x, 490)), max(102, min(y, 476)))
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    robots, goals, drag = ROBOTS.copy(), GOALS.copy(), None
                elif event.key == pygame.K_s:
                    pygame.image.save(screen, str(OUT / "hungarian_scene.png"))

        costs = scene_costs(robots, goals)
        assignment, cost = hungarian(costs)
        screen.fill((249, 250, 252))
        pygame.draw.rect(screen, (221, 226, 233), (20, 82, 485, 411), 1)
        for row, col in enumerate(assignment):
            pygame.draw.line(screen, (41, 143, 111), robots[row], goals[col], 3)
        for points, prefix, color in ((robots, "R", (40, 102, 173)), (goals, "T", (215, 122, 34))):
            for index, point in enumerate(points, 1):
                pygame.draw.circle(screen, color, point, 9)
                screen.blit(small.render(f"{prefix}{index}", True, color), (point[0] + 10, point[1] - 16))

        ink = (42, 49, 61)
        for text, pos in (
            (f"Оптимальная суммарная длина: {cost:.2f} пикс", (20, 25)),
            ("Матрица расстояний, пикс", (530, 80)),
            ("ЛКМ — перетаскивание    R — сброс    S — снимок    Esc — выход", (20, 514)),
        ):
            screen.blit(font.render(text, True, ink), pos)
        for col in range(len(goals)):
            screen.blit(small.render(f"T{col+1}", True, ink), (576 + col * 53, 117))
        for row, values in enumerate(costs):
            screen.blit(small.render(f"R{row+1}", True, ink), (533, 149 + row * 37))
            for col, value in enumerate(values):
                rect = pygame.Rect(564 + col * 53, 138 + row * 37, 53, 37)
                if assignment[row] == col:
                    pygame.draw.rect(screen, (217, 240, 230), rect)
                pygame.draw.rect(screen, (218, 224, 231), rect, 1)
                screen.blit(small.render(f"{value:.0f}", True, ink), (rect.x + 9, rect.y + 10))
        pygame.display.flip()
        clock.tick(50)
    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="решить контрольную матрицу без окна")
    args = parser.parse_args()
    assignment, total = hungarian(MATRIX)
    print("Контрольная матрица из методички:")
    print(", ".join(f"R{i}->T{j+1}" for i, j in enumerate(assignment, 1)))
    print(f"Суммарные затраты: {total}")
    if not args.headless:
        run_window()
