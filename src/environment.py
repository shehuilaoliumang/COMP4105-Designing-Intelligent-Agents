import math
import random
from dataclasses import dataclass, field
from typing import List, Tuple

from src.config import SimulationConfig


class PassiveObject:
    def __init__(self, name: str, x: float, y: float):
        self.name = name
        self.centreX = x
        self.centreY = y

    def getLocation(self) -> Tuple[float, float]:
        return self.centreX, self.centreY


class Dirt(PassiveObject):
    pass


class Charger(PassiveObject):
    pass


class Lamp(PassiveObject):
    pass


class WiFiHub(PassiveObject):
    pass


class Obstacle(PassiveObject):
    def __init__(self, name: str, x: float, y: float, width: float, height: float):
        super().__init__(name, x, y)
        self.width = width
        self.height = height

    def get_bounds(self) -> Tuple[float, float, float, float]:
        left = self.centreX - self.width / 2.0
        top = self.centreY - self.height / 2.0
        right = self.centreX + self.width / 2.0
        bottom = self.centreY + self.height / 2.0
        return left, top, right, bottom


@dataclass
class Environment:
    config: SimulationConfig
    passive_objects: List[PassiveObject] = field(default_factory=list)

    def create_default_environment(self) -> None:
        self.passive_objects.clear()

        # Obstacles for room complexity
        self._create_obstacles()

        # Chargers
        self._create_chargers()

        # Optional lamps
        for i in range(self.config.NUM_LIGHTS):
            x, y = self._random_clear_point(border=100, obstacle_clearance=40)
            lamp = Lamp(name=f"Lamp{i}", x=x, y=y)
            self.passive_objects.append(lamp)

        # WiFi hubs kept for compatibility / future extension
        hub1 = WiFiHub(name="Hub1", x=950, y=50)
        hub2 = WiFiHub(name="Hub2", x=50, y=500)
        self.passive_objects.extend([hub1, hub2])

        # Dirt
        if self.config.DIRT_DISTRIBUTION == "clustered":
            self._create_clustered_dirt()
        else:
            self._create_uniform_dirt()

    # ----------------------------
    # Obstacles / room complexity
    # ----------------------------
    def _create_obstacles(self) -> None:
        if self.config.ROOM_COMPLEXITY != "complex":
            return

        obstacles = [
            # left vertical partition
            Obstacle("Obstacle0", 300, 300, 60, 320),
            # right vertical partition
            Obstacle("Obstacle1", 700, 700, 60, 320),
            # center horizontal partition
            Obstacle("Obstacle2", 500, 500, 260, 60),
        ]

        self.passive_objects.extend(obstacles)

    def get_obstacles(self) -> List[Obstacle]:
        return [obj for obj in self.passive_objects if isinstance(obj, Obstacle)]

    def _point_in_obstacle(self, x: float, y: float, clearance: float = 0.0) -> bool:
        for obstacle in self.get_obstacles():
            left, top, right, bottom = obstacle.get_bounds()
            if (
                left - clearance <= x <= right + clearance
                and top - clearance <= y <= bottom + clearance
            ):
                return True
        return False

    def _random_clear_point(
        self,
        border: int = 50,
        obstacle_clearance: float = 0.0,
    ) -> Tuple[float, float]:
        for _ in range(500):
            x = random.randint(border, self.config.WINDOW_WIDTH - border)
            y = random.randint(border, self.config.WINDOW_HEIGHT - border)

            if not self._point_in_obstacle(x, y, clearance=obstacle_clearance):
                return float(x), float(y)

        # fallback
        return float(self.config.WINDOW_WIDTH // 2), float(self.config.WINDOW_HEIGHT // 2)

    # ----------------------------
    # Chargers
    # ----------------------------
    def _create_chargers(self) -> None:
        charger_positions: List[Tuple[float, float]] = []
        min_spacing = 260.0
        obstacle_clearance = self.config.CHARGING_DISTANCE * 3.0

        for i in range(self.config.NUM_CHARGERS):
            placed = False

            for _ in range(500):
                x, y = self._random_clear_point(border=140, obstacle_clearance=obstacle_clearance)

                ok = True
                for px, py in charger_positions:
                    if math.hypot(x - px, y - py) < min_spacing:
                        ok = False
                        break

                if ok:
                    charger_positions.append((x, y))
                    self.passive_objects.append(
                        Charger(name=f"Charger{i}", x=x, y=y)
                    )
                    placed = True
                    break

            if not placed:
                x, y = self._random_clear_point(border=140, obstacle_clearance=obstacle_clearance)
                charger_positions.append((x, y))
                self.passive_objects.append(
                    Charger(name=f"Charger{i}", x=x, y=y)
                )

    # ----------------------------
    # Dirt
    # ----------------------------
    def _create_uniform_dirt(self) -> None:
        for i in range(self.config.AMOUNT_OF_DIRT):
            x, y = self._random_clear_point(border=50, obstacle_clearance=15)
            dirt = Dirt(name=f"Dirt{i}", x=x, y=y)
            self.passive_objects.append(dirt)

    def _create_clustered_dirt(self) -> None:
        cluster_count = max(1, self.config.DIRT_CLUSTER_COUNT)
        cluster_centres: List[Tuple[float, float]] = []

        for _ in range(cluster_count):
            cx, cy = self._random_clear_point(border=150, obstacle_clearance=80)
            cluster_centres.append((cx, cy))

        for i in range(self.config.AMOUNT_OF_DIRT):
            placed = False

            for _ in range(100):
                cx, cy = random.choice(cluster_centres)
                x = random.gauss(cx, 70)
                y = random.gauss(cy, 70)

                x = max(50, min(self.config.WINDOW_WIDTH - 50, x))
                y = max(50, min(self.config.WINDOW_HEIGHT - 50, y))

                if not self._point_in_obstacle(x, y, clearance=15):
                    self.passive_objects.append(Dirt(name=f"Dirt{i}", x=x, y=y))
                    placed = True
                    break

            if not placed:
                x, y = self._random_clear_point(border=50, obstacle_clearance=15)
                self.passive_objects.append(Dirt(name=f"Dirt{i}", x=x, y=y))

    # ----------------------------
    # Accessors
    # ----------------------------
    def get_passive_objects(self) -> List[PassiveObject]:
        return self.passive_objects

    def get_chargers(self) -> List[Charger]:
        return [obj for obj in self.passive_objects if isinstance(obj, Charger)]

    def get_dirt(self) -> List[Dirt]:
        return [obj for obj in self.passive_objects if isinstance(obj, Dirt)]

    def remove_dirt_by_names(self, dirt_names: List[str]) -> None:
        if not dirt_names:
            return
        dirt_name_set = set(dirt_names)
        self.passive_objects = [
            obj for obj in self.passive_objects
            if not (isinstance(obj, Dirt) and obj.name in dirt_name_set)
        ]