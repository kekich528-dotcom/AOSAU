"""ПР-6. Имитационная модель пчелиной колонии для разведки местности."""
import argparse
import csv
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import random


WIDTH, HEIGHT = 800, 600
DT = 1 / 30
BEE_SPEED = 30.0
ARRIVAL_RADIUS = 25.0
OUT = Path(__file__).resolve().parents[1] / "results" / "pr06"


def find_nearest_flowers(position, flowers):
    distances = sorted((math.dist(position, flower), flower) for flower in flowers)
    nearby = distances[:3]
    return [flower for _, flower in nearby], sum(100 / max(distance, 1) for distance, _ in nearby)


@dataclass
class Bee:
    x: float
    y: float
    angle: float = 0.0
    target: tuple | None = None
    state: str = "idle"
    score: float = 0.0
    used_flowers: list = field(default_factory=list)

    @property
    def pos(self):
        return self.x, self.y

    def assign(self, target, phase):
        self.target = target
        self.state = phase

    def control(self, dt):
        target_angle = math.atan2(self.target[1] - self.y, self.target[0] - self.x)
        angle_error = (target_angle - self.angle + math.pi) % (2 * math.pi) - math.pi
        self.angle += 4 * angle_error * dt
        if abs(angle_error) < math.pi / 3:
            return BEE_SPEED * math.cos(angle_error)
        return 0.0

    def integrate(self, speed, dt):
        self.x += speed * math.cos(self.angle) * dt
        self.y += speed * math.sin(self.angle) * dt

    def behave(self, flowers, dt):
        if self.state == "idle":
            return
        if math.dist(self.pos, self.target) <= ARRIVAL_RADIUS:
            if self.state == "scout":
                self.used_flowers, self.score = find_nearest_flowers(self.pos, flowers)
            self.state = "idle"
            return
        self.integrate(self.control(dt), dt)


@dataclass
class Nest:
    pos: tuple

    def choose_target(self, rng):
        while True:
            angle = rng.uniform(-math.pi, math.pi)
            radius = rng.uniform(100, 200)
            x = self.pos[0] + radius * math.cos(angle)
            y = self.pos[1] + radius * math.sin(angle)
            if 25 <= x <= WIDTH - 25 and 55 <= y <= HEIGHT - 25:
                return x, y


class Colony:
    def __init__(self, seed, cycles):
        self.rng = random.Random(seed)
        self.cycles = cycles
        self.nest = Nest((WIDTH / 2, HEIGHT / 2))
        self.flowers = [(self.rng.randint(50, WIDTH - 50), self.rng.randint(65, HEIGHT - 55))
                        for _ in range(10)]
        self.bees = [Bee(self.nest.pos[0] + self.rng.gauss(0, 3),
                         self.nest.pos[1] + self.rng.gauss(0, 3)) for _ in range(3)]
        self.history = [(self.nest.pos, find_nearest_flowers(self.nest.pos, self.flowers)[1], None)]
        self.launch()

    def launch(self):
        self.phase = "scout"
        for bee in self.bees:
            bee.used_flowers = []
            bee.score = 0.0
            bee.assign(self.nest.choose_target(self.rng), "scout")

    def step(self):
        if self.phase == "done":
            return
        for bee in self.bees:
            bee.behave(self.flowers, DT)
        if any(bee.state != "idle" for bee in self.bees):
            return
        if self.phase == "scout":
            self.winner = max(self.bees, key=lambda bee: bee.score)
            self.next_nest = self.winner.target
            self.phase = "return"
            for bee in self.bees:
                bee.assign(self.nest.pos, "return")
        elif self.phase == "return":
            self.nest.pos = self.next_nest
            score_at_nest = find_nearest_flowers(self.nest.pos, self.flowers)[1]
            self.history.append((self.nest.pos, score_at_nest, self.winner.score))
            self.phase = "move"
            for bee in self.bees:
                bee.assign(self.nest.pos, "move")
        elif len(self.history) - 1 >= self.cycles:
            self.phase = "done"
        else:
            self.launch()


def simulate(colony):
    max_steps = int(50 * colony.cycles / DT)
    for _ in range(max_steps):
        colony.step()
        if colony.phase == "done":
            return
    raise RuntimeError("Колония не завершила все циклы за отведённое модельное время.")


def export_history(colony):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "nest_trajectory.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["iteration", "nest_x_px", "nest_y_px", "nest_score", "winning_bee_score"])
        for index, (position, nest_score, winner_score) in enumerate(colony.history):
            writer.writerow([index, *position, nest_score, winner_score])
    best_index, best = max(enumerate(colony.history), key=lambda entry: entry[1][1])
    print(f"Циклов: {len(colony.history)-1}. Лучшее посещённое положение: "
          f"шаг {best_index}, ({best[0][0]:.1f}, {best[0][1]:.1f}), Q={best[1]:.3f}.")


def draw_scene(surface, colony, font, frame, show_bees):
    import pygame

    surface.fill((249, 250, 252))
    points = [entry[0] for entry in colony.history]
    if len(points) > 1:
        pygame.draw.lines(surface, (126, 158, 177), False, points, 2)
    for point in points:
        pygame.draw.circle(surface, (81, 115, 137), point, 3)
    for flower in colony.flowers:
        pygame.draw.circle(surface, (218, 129, 165), flower, 7)
        pygame.draw.circle(surface, (248, 188, 60), flower, 3)
    pygame.draw.circle(surface, (22, 111, 84), colony.nest.pos, 11, 3)
    if show_bees:
        for index, bee in enumerate(colony.bees, 1):
            if colony.phase == "scout" and bee.target:
                pygame.draw.circle(surface, (74, 151, 108), bee.target, 5, 1)
                flowers, _ = find_nearest_flowers(bee.pos, colony.flowers)
                for flower in flowers:
                    pygame.draw.line(surface, (221, 175, 193), bee.pos, flower, 1)
            wing_size = 3 + frame % 2 * 2
            for sign in (-1, 1):
                pygame.draw.circle(surface, (150, 171, 196), (bee.x, bee.y + sign * 5), wing_size)
            pygame.draw.circle(surface, (226, 155, 40), bee.pos, 6)
            pygame.draw.circle(surface, (78, 70, 56), bee.pos, 6, 1)
            if colony.phase == "scout":
                _, instantaneous_score = find_nearest_flowers(bee.pos, colony.flowers)
                label = f"{index}  Q={instantaneous_score:.2f}"
                surface.blit(font.render(label, True, (62, 70, 80)), (bee.x + 10, bee.y - 17))
    labels = {"scout": "разведка", "return": "возврат", "move": "переселение", "done": "завершено"}
    title = f"ПР-6 · {labels[colony.phase]}    Цикл {len(points)-1}/{colony.cycles}"
    surface.blit(font.render(title, True, (42, 48, 61)), (15, 13))
    if show_bees:
        hint = "Пробел — пауза    R — заново    S — снимок    Esc — выход"
    else:
        hint = "Линия — маршрут переноса гнезда. Розовые точки — цветы."
    surface.blit(font.render(hint, True, (42, 48, 61)), (15, HEIGHT - 28))


def save_route(colony, font):
    import pygame

    route = pygame.Surface((WIDTH, HEIGHT))
    draw_scene(route, colony, font, 0, False)
    pygame.image.save(route, str(OUT / "nest_trajectory.png"))


def run_window(seed, cycles):
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("ПР-6 · Пчелиная колония")
    font = pygame.font.SysFont("arial", 19)
    clock = pygame.time.Clock()
    colony = Colony(seed, cycles)
    frame, paused, exported = 0, False, False
    active = True
    while active:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                active = False
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                active = False
            elif event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_r:
                colony, paused, exported = Colony(seed, cycles), False, False
            elif event.key == pygame.K_s:
                pygame.image.save(screen, str(OUT / "bee_scene.png"))
        if not paused:
            for _ in range(30):
                colony.step()
        if colony.phase == "done" and not exported:
            export_history(colony)
            save_route(colony, font)
            exported = True
        draw_scene(screen, colony, font, frame, True)
        pygame.display.flip()
        frame += 1
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cycles", type=int, default=50)
    parser.add_argument("--headless", action="store_true", help="снимок и CSV без окна")
    parser.add_argument("--csv-only", action="store_true", help="только расчёт и CSV")
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles должен быть положительным")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.headless or args.csv_only:
        colony = Colony(args.seed, args.cycles)
        simulate(colony)
        export_history(colony)
        if not args.csv_only:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
            import pygame
            pygame.init()
            save_route(colony, pygame.font.SysFont("arial", 19))
            pygame.quit()
    else:
        run_window(args.seed, args.cycles)
