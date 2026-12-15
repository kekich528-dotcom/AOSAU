"""GitHub pr1_potential_fields. Навигация робота в потенциальном поле."""
import argparse
import csv
from dataclasses import dataclass
from math import hypot
from pathlib import Path


WIDTH, HEIGHT = 800, 655
DT = 1 / 120
LIMIT = 45.0
DAMPING = 1.75
MAX_SPEED = 225.0
ROBOT_RADIUS = 12.0
GOAL_RADIUS = 8.0
REPULSION_RANGE = 145.0
REFERENCE_DISTANCE = 170.0
POWERS = (1.5, 2.0, 3.0)
GRID = tuple((30 * i, 30 * j) for i in range(1, 21) for j in range(1, 21))
OUT = Path(__file__).resolve().parents[1] / "results" / "git01"


@dataclass(frozen=True)
class Particle:
    x: float
    y: float
    radius: float
    charge: float


def build_scene(group, shape):
    start = (90.0, 105.0)
    goal = Particle(700, 515, GOAL_RADIUS, -10.0)
    if group == 1:
        # L или U из соприкасающихся круглых частиц.
        positions = [(330, 215 + 22 * i) for i in range(6)]
        positions += [(330 + 22 * i, 325) for i in range(1, 6)]
        if shape == "U":
            positions += [(440, 325 - 22 * i) for i in range(1, 6)]
    else:
        # Два пространственно разделённых препятствия по десять частиц.
        positions = [(275 + 22 * col, 200 + 22 * row) for row in range(2) for col in range(5)]
        positions += [(480 + 22 * col, 345 + 22 * row) for row in range(5) for col in range(2)]
    obstacles = tuple(Particle(x, y, 12, 0.24) for x, y in positions)
    return start, goal, obstacles


def field_at(x, y, particles, power):
    """Сила на робот с единичным положительным зарядом."""
    fx = fy = 0.0
    for particle in particles:
        dx, dy = particle.x - x, particle.y - y
        distance = hypot(dx, dy)
        repels = particle.charge > 0
        if distance < 1e-9 or (repels and distance >= REPULSION_RANGE):
            continue
        # Общий масштаб для всех степеней. Отталкивание плавно затухает к границе зоны.
        magnitude = -95 * particle.charge * (REFERENCE_DISTANCE / max(10, distance))**power
        if repels:
            magnitude *= (1 - (distance / REPULSION_RANGE)**2)**2
        fx += magnitude * dx / distance
        fy += magnitude * dy / distance
    return fx, fy


def segment_clearance(x0, y0, x1, y1, obstacle):
    dx, dy = x1 - x0, y1 - y0
    segment_length_sq = dx**2 + dy**2
    if segment_length_sq == 0:
        return hypot(x0 - obstacle.x, y0 - obstacle.y) - obstacle.radius - ROBOT_RADIUS
    t = ((obstacle.x - x0) * dx + (obstacle.y - y0) * dy) / segment_length_sq
    t = max(0.0, min(1.0, t))
    return hypot(x0 + t * dx - obstacle.x, y0 + t * dy - obstacle.y) - obstacle.radius - ROBOT_RADIUS


class Simulation:
    def __init__(self, group, shape, power):
        start, self.goal, self.obstacles = build_scene(group, shape)
        self.x, self.y = start
        self.power = power
        self.vx = self.vy = 0.0
        self.length = self.time = self.idle_time = 0.0
        self.clearance = min(segment_clearance(*start, *start, obj) for obj in self.obstacles)
        self.trajectory = [start]
        self.status = "moving"
        self.particles = (self.goal, *self.obstacles)

    def step(self):
        if self.status != "moving":
            return
        fx, fy = field_at(self.x, self.y, self.particles, self.power)
        mass = 1.0
        self.vx = (self.vx + fx / mass * DT) / (1 + DAMPING * DT)
        self.vy = (self.vy + fy / mass * DT) / (1 + DAMPING * DT)
        scale = max(1.0, hypot(self.vx, self.vy) / MAX_SPEED)
        self.vx, self.vy = self.vx / scale, self.vy / scale
        x1 = max(ROBOT_RADIUS, min(WIDTH - ROBOT_RADIUS, self.x + self.vx * DT))
        y1 = max(ROBOT_RADIUS, min(HEIGHT - ROBOT_RADIUS, self.y + self.vy * DT))
        if x1 in (ROBOT_RADIUS, WIDTH - ROBOT_RADIUS):
            self.vx = 0.0
        if y1 in (ROBOT_RADIUS, HEIGHT - ROBOT_RADIUS):
            self.vy = 0.0
        clearance = min(segment_clearance(self.x, self.y, x1, y1, obj) for obj in self.obstacles)
        if clearance < 0:
            x1, y1 = self.x, self.y
            self.vx = self.vy = 0.0
        else:
            self.clearance = min(self.clearance, clearance)

        distance = hypot(x1 - self.x, y1 - self.y)
        self.length += distance
        self.x, self.y = x1, y1
        self.time += DT
        self.idle_time = self.idle_time + DT if distance < 0.02 else 0.0
        if hypot(x1 - self.trajectory[-1][0], y1 - self.trajectory[-1][1]) >= 3:
            self.trajectory.append((x1, y1))

        if hypot(self.x - self.goal.x, self.y - self.goal.y) <= ROBOT_RADIUS + GOAL_RADIUS:
            self.status = "reached"
        elif self.idle_time >= 2.5:
            self.status = "stalled"
        elif self.time >= LIMIT:
            self.status = "time_limit"
        if self.status != "moving" and self.trajectory[-1] != (self.x, self.y):
            self.trajectory.append((self.x, self.y))


def export_comparison(group, shape):
    OUT.mkdir(parents=True, exist_ok=True)
    label = shape.lower() if group == 1 else "two_obstacles"
    with (OUT / f"g{group}_{label}_comparison.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["power", "status", "path_px", "time_s", "closest_obstacle_clearance_px",
                         "goal_center_distance_px"])
        for power in POWERS:
            sim = Simulation(group, shape, power)
            while sim.status == "moving":
                sim.step()
            final_distance = hypot(sim.x - sim.goal.x, sim.y - sim.goal.y)
            writer.writerow([power, sim.status, sim.length, sim.time, sim.clearance, final_distance])
            print(f"p={power:3.1f} {sim.status:10}  L={sim.length:7.2f} px  "
                  f"t={sim.time:5.2f} s  зазор={sim.clearance:6.2f} px")


def draw_field(screen, simulation):
    import pygame

    for x, y in GRID:
        fx, fy = field_at(x, y, simulation.particles, simulation.power)
        norm = hypot(fx, fy)
        if norm < 1e-9:
            continue
        ux, uy = fx / norm, fy / norm
        length = 6 + 13 * norm / (norm + 250)
        tip = x + length * ux, y + length * uy
        back = tip[0] - 4.5 * ux, tip[1] - 4.5 * uy
        color = (155, 173, 190)
        pygame.draw.line(screen, color, (x, y), tip)
        for side in (-1, 1):
            wing = back[0] - side * 2.8 * uy, back[1] + side * 2.8 * ux
            pygame.draw.line(screen, color, tip, wing)


def run_window(group, shape, power, vectors):
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT + 64))
    pygame.display.set_caption("GitHub · Метод потенциальных полей")
    font = pygame.font.SysFont("arial", 18)
    clock = pygame.time.Clock()
    simulation = Simulation(group, shape, power)
    names = {"moving": "движение", "reached": "цель достигнута",
             "stalled": "остановка", "time_limit": "лимит времени"}
    active = True
    while active:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                active = False
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                active = False
            elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                power = POWERS[event.key - pygame.K_1]
                simulation = Simulation(group, shape, power)
            elif event.key == pygame.K_r:
                simulation = Simulation(group, shape, power)
            elif event.key == pygame.K_v:
                vectors = not vectors
            elif event.key == pygame.K_s:
                filename = f"g{group}_{shape.lower()}_power_{power:g}.png"
                pygame.image.save(screen, str(OUT / filename))

        for _ in range(4):
            simulation.step()
        screen.fill((249, 250, 252))
        if vectors:
            draw_field(screen, simulation)
        if len(simulation.trajectory) > 1:
            pygame.draw.lines(screen, (39, 133, 104), False, simulation.trajectory, 2)
        for obs in simulation.obstacles:
            pygame.draw.circle(screen, (59, 117, 173), (obs.x, obs.y), obs.radius)
            pygame.draw.circle(screen, (32, 77, 132), (obs.x, obs.y), obs.radius, 1)
        goal = simulation.goal
        pygame.draw.circle(screen, (204, 67, 55), (goal.x, goal.y), goal.radius)
        pygame.draw.circle(screen, (44, 153, 117), (simulation.x, simulation.y), ROBOT_RADIUS)
        pygame.draw.line(screen, (213, 219, 228), (0, HEIGHT), (WIDTH, HEIGHT))
        caption = (f"Группа {group}    p={power:g}    L={simulation.length:.1f} пикс    "
                   f"t={simulation.time:.1f} с    {names[simulation.status]}")
        controls = "1/2/3 — степень    V — поле    R — заново    S — снимок    Esc — выход"
        for y, text in ((HEIGHT + 8, caption), (HEIGHT + 33, controls)):
            screen.blit(font.render(text, True, (38, 45, 54)), (12, y))
        pygame.display.flip()
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=(1, 2), type=int, default=2)
    parser.add_argument("--shape", choices=("L", "U"), default="U", help="форма препятствия для группы 1")
    parser.add_argument("--power", choices=POWERS, type=float, default=2)
    parser.add_argument("--no-vectors", action="store_true", help="не показывать поле при запуске")
    parser.add_argument("--headless", action="store_true", help="сравнить степени и записать CSV без окна")
    args = parser.parse_args()
    export_comparison(args.group, args.shape)
    if not args.headless:
        run_window(args.group, args.shape, args.power, not args.no_vectors)
