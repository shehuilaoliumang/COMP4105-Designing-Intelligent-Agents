import math
import random
from typing import List, Optional, Tuple

import numpy as np

# from config import SimulationConfig
from src.config import SimulationConfig
from src.environment import Charger, Dirt, Lamp, PassiveObject
from src.metrics import SimulationMetrics


class Brain:
    def __init__(self, bot: "Bot", config: SimulationConfig):
        self.bot = bot
        self.config = config

        self.map = np.zeros((self.config.GRID_ROWS, self.config.GRID_COLS), dtype=np.int16)

        self.target_cell: Optional[Tuple[int, int]] = None
        self.target_kind: Optional[str] = None  # "unexplored", "dirty", None
        self.mode: str = "cleaning"

        # local cleaning mode
        self.local_cleaning_steps_without_gain: int = 0
        self.last_dirt_collected_seen: int = 0

        # tunable scoring weights
        self.dirt_density_weight: float = 12.0
        self.distance_weight: float = 0.03

        # local cleaning behaviour
        self.max_local_no_gain_steps: int = 25

    def update_map(self, x: float, y: float, metrics: SimulationMetrics) -> None:
        cell_x = int(math.floor(x / self.config.CELL_WIDTH)) % self.config.GRID_COLS
        cell_y = int(math.floor(y / self.config.CELL_HEIGHT)) % self.config.GRID_ROWS
        self.map[cell_y, cell_x] = 1
        metrics.record_cell_visit(cell_x, cell_y)

    def cell_center(self, cell_x: int, cell_y: int) -> Tuple[float, float]:
        target_x = cell_x * self.config.CELL_WIDTH + self.config.CELL_WIDTH / 2.0
        target_y = cell_y * self.config.CELL_HEIGHT + self.config.CELL_HEIGHT / 2.0
        return target_x, target_y

    def current_cell(self, x: float, y: float) -> Tuple[int, int]:
        cell_x = int(math.floor(x / self.config.CELL_WIDTH)) % self.config.GRID_COLS
        cell_y = int(math.floor(y / self.config.CELL_HEIGHT)) % self.config.GRID_ROWS
        return cell_x, cell_y

    def choose_nearest_unexplored(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        best_cell = None
        best_dist = float("inf")

        for cell_y in range(self.config.GRID_ROWS):
            for cell_x in range(self.config.GRID_COLS):
                if self.map[cell_y, cell_x] == 0:
                    centre_x, centre_y = self.cell_center(cell_x, cell_y)
                    dist = math.hypot(x - centre_x, y - centre_y)
                    if dist < best_dist:
                        best_dist = dist
                        best_cell = (cell_x, cell_y)

        return best_cell

    def build_dirty_cell_counts(self, passive_objects: List[PassiveObject]) -> np.ndarray:
        dirty_counts = np.zeros((self.config.GRID_ROWS, self.config.GRID_COLS), dtype=np.int16)

        for obj in passive_objects:
            if isinstance(obj, Dirt):
                cell_x = int(math.floor(obj.centreX / self.config.CELL_WIDTH)) % self.config.GRID_COLS
                cell_y = int(math.floor(obj.centreY / self.config.CELL_HEIGHT)) % self.config.GRID_ROWS
                dirty_counts[cell_y, cell_x] += 1

        return dirty_counts

    def count_nearby_dirt_density(
        self,
        dirty_counts: np.ndarray,
        cell_x: int,
        cell_y: int,
    ) -> int:
        total = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx = cell_x + dx
                ny = cell_y + dy
                if 0 <= nx < self.config.GRID_COLS and 0 <= ny < self.config.GRID_ROWS:
                    total += int(dirty_counts[ny, nx])
        return total

    def choose_best_dirty_cell(
        self,
        x: float,
        y: float,
        passive_objects: List[PassiveObject],
    ) -> Optional[Tuple[int, int]]:
        dirty_counts = self.build_dirty_cell_counts(passive_objects)

        best_cell = None
        best_score = float("-inf")

        for cell_y in range(self.config.GRID_ROWS):
            for cell_x in range(self.config.GRID_COLS):
                if dirty_counts[cell_y, cell_x] <= 0:
                    continue

                centre_x, centre_y = self.cell_center(cell_x, cell_y)
                distance = math.hypot(x - centre_x, y - centre_y)

                nearby_dirt_count = self.count_nearby_dirt_density(dirty_counts, cell_x, cell_y)
                score = self.dirt_density_weight * nearby_dirt_count - self.distance_weight * distance

                if score > best_score:
                    best_score = score
                    best_cell = (cell_x, cell_y)

        return best_cell

    def cell_still_has_dirt(
        self,
        cell: Tuple[int, int],
        passive_objects: List[PassiveObject],
    ) -> bool:
        target_x, target_y = cell
        for obj in passive_objects:
            if isinstance(obj, Dirt):
                cell_x = int(math.floor(obj.centreX / self.config.CELL_WIDTH)) % self.config.GRID_COLS
                cell_y = int(math.floor(obj.centreY / self.config.CELL_HEIGHT)) % self.config.GRID_ROWS
                if (cell_x, cell_y) == (target_x, target_y):
                    return True
        return False

    def nearby_area_has_dirt(
        self,
        center_cell: Tuple[int, int],
        passive_objects: List[PassiveObject],
        radius: int = 1,
    ) -> bool:
        cx, cy = center_cell
        for obj in passive_objects:
            if isinstance(obj, Dirt):
                cell_x = int(math.floor(obj.centreX / self.config.CELL_WIDTH)) % self.config.GRID_COLS
                cell_y = int(math.floor(obj.centreY / self.config.CELL_HEIGHT)) % self.config.GRID_ROWS
                if abs(cell_x - cx) <= radius and abs(cell_y - cy) <= radius:
                    return True
        return False

    def update_mode(self, battery: int, charger_signal_sum: float) -> None:
        if charger_signal_sum > 200 and battery < self.config.BATTERY_CAPACITY:
            self.mode = "charging"
        elif battery < self.config.LOW_BATTERY_THRESHOLD:
            self.mode = "seeking_charger"
        else:
            self.mode = "cleaning"

    def steer_to_point(
        self,
        x: float,
        y: float,
        theta: float,
        target_x: float,
        target_y: float,
    ) -> Tuple[float, float]:
        target_dir = math.atan2(target_y - y, target_x - x)
        angle_diff = (target_dir - theta + math.pi) % (2 * math.pi) - math.pi

        if angle_diff > self.config.ANGLE_TOLERANCE:
            speed_left = self.config.TURN_SPEED_FAST
            speed_right = self.config.TURN_SPEED_SLOW
        elif angle_diff < -self.config.ANGLE_TOLERANCE:
            speed_left = self.config.TURN_SPEED_SLOW
            speed_right = self.config.TURN_SPEED_FAST
        else:
            speed_left = self.config.FORWARD_SPEED
            speed_right = self.config.FORWARD_SPEED

        return speed_left, speed_right

    def refresh_cleaning_target(
        self,
        x: float,
        y: float,
        passive_objects: List[PassiveObject],
        metrics: SimulationMetrics,
    ) -> None:
        current_cell = self.current_cell(x, y)

        # maintain dirty target locally while area is still useful
        if self.target_cell is not None and self.target_kind == "dirty":
            if metrics.dirt_collected > self.last_dirt_collected_seen:
                self.local_cleaning_steps_without_gain = 0
                self.last_dirt_collected_seen = metrics.dirt_collected
            else:
                self.local_cleaning_steps_without_gain += 1

            if self.nearby_area_has_dirt(self.target_cell, passive_objects, radius=1):
                if self.local_cleaning_steps_without_gain < self.max_local_no_gain_steps:
                    return

            self.target_cell = None
            self.target_kind = None
            self.local_cleaning_steps_without_gain = 0

        # keep unexplored target if still unexplored
        if self.target_cell is not None and self.target_kind == "unexplored":
            tx, ty = self.target_cell
            if self.map[ty, tx] == 0:
                return
            self.target_cell = None
            self.target_kind = None

        # if current cell / nearby cells still dirty, prefer local area once exploration is done
        unexplored = self.choose_nearest_unexplored(x, y)
        if unexplored is not None:
            self.target_cell = unexplored
            self.target_kind = "unexplored"
            return

        if self.nearby_area_has_dirt(current_cell, passive_objects, radius=1):
            self.target_cell = current_cell
            self.target_kind = "dirty"
            self.local_cleaning_steps_without_gain = 0
            self.last_dirt_collected_seen = metrics.dirt_collected
            return

        best_dirty = self.choose_best_dirty_cell(x, y, passive_objects)
        if best_dirty is not None:
            self.target_cell = best_dirty
            self.target_kind = "dirty"
            self.local_cleaning_steps_without_gain = 0
            self.last_dirt_collected_seen = metrics.dirt_collected
            return

        self.target_cell = None
        self.target_kind = None
        self.local_cleaning_steps_without_gain = 0

    def think_and_act(
        self,
        light_l: float,
        light_r: float,
        charger_l: float,
        charger_r: float,
        x: float,
        y: float,
        theta: float,
        sl: float,
        sr: float,
        battery: int,
        metrics: SimulationMetrics,
        passive_objects: List[PassiveObject],
    ) -> Tuple[float, float, Optional[float], Optional[float]]:
        del light_l, light_r, sl, sr

        new_x = None
        new_y = None

        charger_signal_sum = charger_l + charger_r
        self.update_mode(battery, charger_signal_sum)

        if self.mode == "charging":
            speed_left = 0.0
            speed_right = 0.0
            self.target_cell = None
            self.target_kind = None
            self.local_cleaning_steps_without_gain = 0

        elif self.mode == "seeking_charger":
            if charger_r > charger_l:
                speed_left = 2.0
                speed_right = -2.0
            elif charger_r < charger_l:
                speed_left = -2.0
                speed_right = 2.0
            else:
                speed_left = self.config.FORWARD_SPEED
                speed_right = self.config.FORWARD_SPEED

            if abs(charger_r - charger_l) < max(charger_l, 1.0) * 0.1:
                speed_left = self.config.FORWARD_SPEED
                speed_right = self.config.FORWARD_SPEED

            self.target_cell = None
            self.target_kind = None
            self.local_cleaning_steps_without_gain = 0

        else:
            self.refresh_cleaning_target(x, y, passive_objects, metrics)

            if self.target_cell is not None:
                target_x, target_y = self.cell_center(*self.target_cell)
                distance_to_target = math.hypot(x - target_x, y - target_y)

                if self.target_kind == "unexplored":
                    if distance_to_target < self.config.TARGET_REACHED_DISTANCE:
                        self.target_cell = None
                        self.target_kind = None
                        speed_left = 0.0
                        speed_right = 0.0
                    else:
                        speed_left, speed_right = self.steer_to_point(
                            x, y, theta, target_x, target_y
                        )

                elif self.target_kind == "dirty":
                    # stay committed to local dirty region longer
                    if distance_to_target < self.config.TARGET_REACHED_DISTANCE:
                        speed_left = self.config.FORWARD_SPEED * 0.8
                        speed_right = self.config.FORWARD_SPEED * 0.8
                    else:
                        speed_left, speed_right = self.steer_to_point(
                            x, y, theta, target_x, target_y
                        )

                else:
                    speed_left = self.config.FORWARD_SPEED
                    speed_right = self.config.FORWARD_SPEED
            else:
                # no useful target left: move slowly instead of wandering aggressively
                speed_left = self.config.FORWARD_SPEED * 0.5
                speed_right = self.config.FORWARD_SPEED * 0.5

        if x > self.config.WINDOW_WIDTH:
            new_x = 0
        if x < 0:
            new_x = self.config.WINDOW_WIDTH
        if y > self.config.WINDOW_HEIGHT:
            new_y = 0
        if y < 0:
            new_y = self.config.WINDOW_HEIGHT

        self.update_map(x, y, metrics)
        return speed_left, speed_right, new_x, new_y


class Bot:
    def __init__(self, name: str, config: SimulationConfig):
        self.name = name
        self.config = config

        self.x = random.randint(100, self.config.WINDOW_WIDTH - 100)
        self.y = random.randint(100, self.config.WINDOW_HEIGHT - 100)
        self.theta = random.uniform(0.0, 2.0 * math.pi)

        self.ll = self.config.ROBOT_AXLE_WIDTH
        self.sl = 0.0
        self.sr = 0.0
        self.battery = self.config.BATTERY_CAPACITY

        self.sensor_positions = [0.0, 0.0, 0.0, 0.0]

        self.brain = Brain(self, self.config)

        self.was_charging_last_step = False
        self.is_depleted = False

    @property
    def mode(self) -> str:
        return self.brain.mode

    @property
    def target_cell(self) -> Optional[Tuple[int, int]]:
        return self.brain.target_cell

    @property
    def explored_map(self):
        return self.brain.map

    @property
    def target_kind(self) -> Optional[str]:
        return self.brain.target_kind

    def set_position(self, x: float, y: float, theta: Optional[float] = None) -> None:
        self.x = x
        self.y = y
        if theta is not None:
            self.theta = theta

    def distance_to(self, obj: PassiveObject) -> float:
        xx, yy = obj.getLocation()
        return math.sqrt((self.x - xx) ** 2 + (self.y - yy) ** 2)

    def sense_light(self, passive_objects: List[PassiveObject]) -> Tuple[float, float]:
        light_l = 0.0
        light_r = 0.0

        for obj in passive_objects:
            if isinstance(obj, Lamp):
                lx, ly = obj.getLocation()
                distance_l = math.sqrt(
                    (lx - self.sensor_positions[0]) ** 2 +
                    (ly - self.sensor_positions[1]) ** 2
                )
                distance_r = math.sqrt(
                    (lx - self.sensor_positions[2]) ** 2 +
                    (ly - self.sensor_positions[3]) ** 2
                )
                distance_l = max(distance_l, 1.0)
                distance_r = max(distance_r, 1.0)

                light_l += 200000 / (distance_l * distance_l)
                light_r += 200000 / (distance_r * distance_r)

        return light_l, light_r

    def sense_chargers(self, passive_objects: List[PassiveObject]) -> Tuple[float, float]:
        charger_l = 0.0
        charger_r = 0.0

        for obj in passive_objects:
            if isinstance(obj, Charger):
                lx, ly = obj.getLocation()
                distance_l = math.sqrt(
                    (lx - self.sensor_positions[0]) ** 2 +
                    (ly - self.sensor_positions[1]) ** 2
                )
                distance_r = math.sqrt(
                    (lx - self.sensor_positions[2]) ** 2 +
                    (ly - self.sensor_positions[3]) ** 2
                )
                distance_l = max(distance_l, 1.0)
                distance_r = max(distance_r, 1.0)

                charger_l += 200000 / (distance_l * distance_l)
                charger_r += 200000 / (distance_r * distance_r)

        return charger_l, charger_r

    def think_and_act(
        self,
        passive_objects: List[PassiveObject],
        metrics: SimulationMetrics,
    ) -> None:
        light_l, light_r = self.sense_light(passive_objects)
        charger_l, charger_r = self.sense_chargers(passive_objects)

        self.sl, self.sr, xx, yy = self.brain.think_and_act(
            light_l=light_l,
            light_r=light_r,
            charger_l=charger_l,
            charger_r=charger_r,
            x=self.x,
            y=self.y,
            theta=self.theta,
            sl=self.sl,
            sr=self.sr,
            battery=self.battery,
            metrics=metrics,
            passive_objects=passive_objects,
        )

        if xx is not None:
            self.x = xx
        if yy is not None:
            self.y = yy

    def update(self, passive_objects: List[PassiveObject], dt: float, metrics: SimulationMetrics) -> None:
        if self.battery > 0:
            self.battery -= self.config.BATTERY_DRAIN_PER_STEP

        charging_now = False
        for obj in passive_objects:
            if isinstance(obj, Charger) and self.distance_to(obj) < self.config.CHARGING_DISTANCE:
                self.battery += self.config.CHARGING_RATE
                charging_now = True

        self.battery = min(self.battery, self.config.BATTERY_CAPACITY)

        if charging_now and not self.was_charging_last_step:
            metrics.charging_events += 1
        self.was_charging_last_step = charging_now

        if self.battery <= 0:
            self.battery = 0
            self.sl = 0.0
            self.sr = 0.0
            if not self.is_depleted:
                metrics.depleted_robots += 1
                self.is_depleted = True

        self.move(dt)

    def move(self, dt: float) -> None:
        if self.battery == 0:
            self.sl = 0.0
            self.sr = 0.0

        if self.sl == self.sr:
            r = 0.0
        else:
            r = (self.ll / 2.0) * ((self.sr + self.sl) / (self.sl - self.sr))

        omega = (self.sl - self.sr) / self.ll
        iccx = self.x - r * math.sin(self.theta)
        iccy = self.y + r * math.cos(self.theta)

        m = np.matrix([
            [math.cos(omega * dt), -math.sin(omega * dt), 0],
            [math.sin(omega * dt),  math.cos(omega * dt), 0],
            [0, 0, 1]
        ])
        v1 = np.matrix([[self.x - iccx], [self.y - iccy], [self.theta]])
        v2 = np.matrix([[iccx], [iccy], [omega * dt]])
        newv = np.add(np.dot(m, v1), v2)

        new_x = newv.item(0)
        new_y = newv.item(1)
        new_theta = newv.item(2) % (2.0 * math.pi)

        self.x = new_x
        self.y = new_y
        self.theta = new_theta

        if self.sl == self.sr:
            self.x += self.sr * math.cos(self.theta)
            self.y += self.sr * math.sin(self.theta)

    def update_sensor_positions(self) -> None:
        self.sensor_positions = [
            (self.x + 20 * math.sin(self.theta)) + 30 * math.sin((math.pi / 2.0) - self.theta),
            (self.y - 20 * math.cos(self.theta)) + 30 * math.cos((math.pi / 2.0) - self.theta),
            (self.x - 20 * math.sin(self.theta)) + 30 * math.sin((math.pi / 2.0) - self.theta),
            (self.y + 20 * math.cos(self.theta)) + 30 * math.cos((math.pi / 2.0) - self.theta),
        ]

    def collect_dirt(
        self,
        passive_objects: List[PassiveObject],
        metrics: SimulationMetrics,
    ) -> List[str]:
        collected_names: List[str] = []

        for obj in passive_objects:
            if isinstance(obj, Dirt):
                if self.distance_to(obj) < self.config.ROBOT_BODY_RADIUS:
                    collected_names.append(obj.name)
                    metrics.dirt_collected += 1

        return collected_names