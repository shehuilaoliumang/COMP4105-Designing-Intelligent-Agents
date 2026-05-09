from dataclasses import dataclass, field
from typing import Set, Tuple


@dataclass
class SimulationMetrics:
    initial_dirt: int = 0
    remaining_dirt: int = 0
    dirt_collected: int = 0

    steps: int = 0
    total_robot_steps: int = 0

    charging_events: int = 0
    depleted_robots: int = 0

    termination_reason: str = ""
    success: bool = False

    visited_cells: Set[Tuple[int, int]] = field(default_factory=set)
    total_visits: int = 0

    def record_cell_visit(self, cell_x: int, cell_y: int) -> None:
        self.visited_cells.add((cell_x, cell_y))
        self.total_visits += 1

    @property
    def coverage(self) -> float:
        if self.total_visits == 0:
            return 0.0
        explored_unique = len(self.visited_cells)
        return explored_unique / 100.0  # 10x10 grid

    @property
    def redundant_visits(self) -> int:
        return max(0, self.total_visits - len(self.visited_cells))

    def to_dict(self) -> dict:
        return {
            "initial_dirt": self.initial_dirt,
            "remaining_dirt": self.remaining_dirt,
            "dirt_collected": self.dirt_collected,
            "steps": self.steps,
            "total_robot_steps": self.total_robot_steps,
            "coverage": round(self.coverage, 3),
            "redundant_visits": self.redundant_visits,
            "charging_events": self.charging_events,
            "depleted_robots": self.depleted_robots,
            "termination_reason": self.termination_reason,
            "success": self.success,
        }