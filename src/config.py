from dataclasses import dataclass
from typing import Optional


@dataclass
class SimulationConfig:
    # Agent strategy
    # AGENT_STRATEGY: str = "baseline"
    # AGENT_STRATEGY: str = "improved_v2"
    # AGENT_STRATEGY: str = "zone_based"
    AGENT_STRATEGY: str = "shared_map"
    # AGENT_STRATEGY: str = "pheromone_based"

    # Window / map
    WINDOW_WIDTH: int = 1000
    WINDOW_HEIGHT: int = 1000
    GRID_COLS: int = 10
    GRID_ROWS: int = 10

    # Timing
    GUI_DELAY_MS: int = 50
    DT: float = 1.0
    MAX_STEPS: int = 5000

    # Experiment control
    RANDOM_SEED: Optional[int] = 42
    NUM_EXPERIMENT_RUNS: int = 10 # 实验运行次数
    TERMINATION_MODE: str = "cleaning"   # "cleaning", "coverage", "either"

    # Robots
    NUM_ROBOTS: int = 2  # 机器人数量
    ROBOT_AXLE_WIDTH: float = 60.0
    ROBOT_BODY_RADIUS: float = 30.0

    # Battery
    BATTERY_CAPACITY: int = 1000
    LOW_BATTERY_THRESHOLD: int = 600
    CHARGING_DISTANCE: float = 80.0
    CHARGING_RATE: int = 10
    BATTERY_DRAIN_PER_STEP: int = 1

    # Chargers
    NUM_CHARGERS: int = 2
    CHARGER_CAPACITY: int = 4
    CHARGER_RELEASE_RATIO: float = 0.95

    # Movement
    FORWARD_SPEED: float = 5.0
    TURN_SPEED_FAST: float = 2.5
    TURN_SPEED_SLOW: float = -1.0
    ANGLE_TOLERANCE: float = 0.15
    TARGET_REACHED_DISTANCE: float = 35.0

    # Dirt / environment
    AMOUNT_OF_DIRT: int = 300
    NUM_LIGHTS: int = 0
    # ROOM_COMPLEXITY: str = "simple"      # "simple" / "complex"
    ROOM_COMPLEXITY: str = "complex"      # "simple" / "complex"
    DIRT_DISTRIBUTION: str = "uniform"   # "uniform" / "clustered"
    # DIRT_DISTRIBUTION: str = "clustered"   # "uniform" / "clustered"1
    DIRT_CLUSTER_COUNT: int = 3

    # Visual
    SHOW_MAP: bool = True
    SHOW_TARGET: bool = True
    SHOW_STATUS_TEXT: bool = True

    @property
    def CELL_WIDTH(self) -> float:
        return self.WINDOW_WIDTH / self.GRID_COLS

    @property
    def CELL_HEIGHT(self) -> float:
        return self.WINDOW_HEIGHT / self.GRID_ROWS