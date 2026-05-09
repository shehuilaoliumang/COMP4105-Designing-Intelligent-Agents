import gc
import heapq
import math
import random
import weakref
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import SimulationConfig
from src.environment import Charger, Dirt, Lamp, Obstacle, PassiveObject
from src.metrics import SimulationMetrics


class Brain:
    # Shared state for one simulation run
    _shared_map: Optional[np.ndarray] = None
    _claims: Dict[Tuple[int, int], str] = {}
    _live_brains = weakref.WeakSet()

    @classmethod
    def _reset_shared_state(cls, config: SimulationConfig) -> None:
        cls._shared_map = np.zeros((config.GRID_ROWS, config.GRID_COLS), dtype=np.int16)
        cls._claims = {}

    @classmethod
    def _ensure_shared_state(cls, config: SimulationConfig) -> None:
        gc.collect()
        if (
            cls._shared_map is None
            or cls._shared_map.shape != (config.GRID_ROWS, config.GRID_COLS)
            or len(cls._live_brains) == 0
        ):
            cls._reset_shared_state(config)

    def __init__(self, bot: "Bot", config: SimulationConfig):
        self.bot = bot
        self.config = config

        Brain._ensure_shared_state(self.config)
        Brain._live_brains.add(self)

        assert Brain._shared_map is not None
        self.map: np.ndarray = Brain._shared_map
        self._last_passive_objects: List[PassiveObject] = []

        # Cache stable geometry values to avoid any accidental config misuse later
        self.grid_rows: int = int(config.GRID_ROWS)
        self.grid_cols: int = int(config.GRID_COLS)
        self.cell_width: float = float(config.CELL_WIDTH)
        self.cell_height: float = float(config.CELL_HEIGHT)

        self.target_cell: Optional[Tuple[int, int]] = None
        self.target_kind: Optional[str] = None
        self.mode: str = "cleaning"

        # Stuck / recovery
        self.prev_position: Optional[Tuple[float, float]] = None
        self.prev_goal_signature: Optional[Tuple] = None
        self.prev_goal_distance: Optional[float] = None
        self.stuck_counter: int = 0
        self.max_stuck_steps: int = 18
        self.last_dirt_collected_seen: int = 0

        self.recovery_steps_remaining: int = 0
        self.recovery_turn_direction: int = 1
        self.recovery_total_steps: int = 10
        self.recovery_cooldown_steps: int = 0

        # Fine planning grid
        self.plan_cols: int = max(self.grid_cols * 2, 20)
        self.plan_rows: int = max(self.grid_rows * 2, 20)
        self.plan_cell_width: float = self.config.WINDOW_WIDTH / self.plan_cols
        self.plan_cell_height: float = self.config.WINDOW_HEIGHT / self.plan_rows

        # Cached path
        self.path_cells: List[Tuple[int, int]] = []
        self.path_goal_key: Optional[Tuple] = None

    # -------------------------------------------------
    # Shared coordination helpers
    # -------------------------------------------------
    def _coerce_passive_objects(self, passive_objects) -> List[PassiveObject]:
        if isinstance(passive_objects, list):
            return passive_objects
        if isinstance(passive_objects, tuple):
            return list(passive_objects)
        if self._last_passive_objects:
            return self._last_passive_objects
        return [passive_objects]

    def _prune_claims(self) -> None:
        live_names = {brain.bot.name for brain in Brain._live_brains}
        stale = [cell for cell, owner in Brain._claims.items() if owner not in live_names]
        for cell in stale:
            Brain._claims.pop(cell, None)

    def _is_claimed_by_other(self, cell: Tuple[int, int]) -> bool:
        owner = Brain._claims.get(cell)
        return owner is not None and owner != self.bot.name

    def _assign_target(self, cell: Optional[Tuple[int, int]], kind: Optional[str]) -> None:
        if self.target_cell is not None and self.target_cell != cell:
            owner = Brain._claims.get(self.target_cell)
            if owner == self.bot.name:
                Brain._claims.pop(self.target_cell, None)

        self.target_cell = cell
        self.target_kind = kind

        if cell is not None:
            Brain._claims[cell] = self.bot.name

    def _clear_target(self) -> None:
        self._assign_target(None, None)

    def _release_claim(self) -> None:
        if self.target_cell is None:
            return
        owner = Brain._claims.get(self.target_cell)
        if owner == self.bot.name:
            Brain._claims.pop(self.target_cell, None)

    def _other_bot_positions(self) -> List[Tuple[float, float]]:
        positions: List[Tuple[float, float]] = []
        for brain in Brain._live_brains:
            if brain.bot.name == self.bot.name:
                continue
            positions.append((brain.bot.x, brain.bot.y))
        return positions

    def _claim_crowding_penalty(self, cell: Tuple[int, int], radius_cells: int = 2) -> float:
        cx, cy = cell
        penalty = 0.0

        for (ox, oy), owner in Brain._claims.items():
            if owner == self.bot.name:
                continue

            manhattan = abs(cx - ox) + abs(cy - oy)

            if manhattan == 0:
                penalty += 1e6
            elif manhattan <= radius_cells:
                penalty += (radius_cells + 1 - manhattan) * 120.0

        return penalty

    def _bot_crowding_penalty(
        self,
        target_x: float,
        target_y: float,
        radius_px: float = 180.0,
    ) -> float:
        penalty = 0.0

        for bx, by in self._other_bot_positions():
            dist = math.hypot(target_x - bx, target_y - by)
            if dist < radius_px:
                penalty += (radius_px - dist) * 2.0

        return penalty

    def _target_score(
        self,
        x: float,
        y: float,
        cell: Tuple[int, int],
        avoid_claimed: bool = True,
    ) -> float:
        if avoid_claimed and self._is_claimed_by_other(cell):
            return float("inf")

        tx, ty = self.cell_center(cell[0], cell[1])

        distance_cost = math.hypot(x - tx, y - ty)
        claim_penalty = self._claim_crowding_penalty(cell, radius_cells=2)
        bot_penalty = self._bot_crowding_penalty(tx, ty, radius_px=180.0)

        return distance_cost + claim_penalty + bot_penalty

    # -------------------------------------------------
    # Exploration map
    # -------------------------------------------------
    def update_map(self, x: float, y: float, metrics: SimulationMetrics) -> None:
        cell_x = int(math.floor(x / self.cell_width)) % self.grid_cols
        cell_y = int(math.floor(y / self.cell_height)) % self.grid_rows
        self.map[cell_y, cell_x] = 1
        metrics.record_cell_visit(cell_x, cell_y)

    def cell_center(self, cell_x: int, cell_y: int) -> Tuple[float, float]:
        target_x = cell_x * self.cell_width + self.cell_width / 2.0
        target_y = cell_y * self.cell_height + self.cell_height / 2.0
        return target_x, target_y

    def current_cell(self, x: float, y: float) -> Tuple[int, int]:
        cell_x = int(math.floor(x / self.cell_width)) % self.grid_cols
        cell_y = int(math.floor(y / self.cell_height)) % self.grid_rows
        return cell_x, cell_y

    # -------------------------------------------------
    # Cleaning target selection
    # -------------------------------------------------
    def choose_nearest_unexplored(
        self,
        x: float,
        y: float,
        avoid_claimed: bool = True,
    ) -> Optional[Tuple[int, int]]:
        best_cell = None
        best_score = float("inf")

        for cell_y in range(self.grid_rows):
            for cell_x in range(self.grid_cols):
                if self.map[cell_y, cell_x] != 0:
                    continue

                cell = (cell_x, cell_y)
                score = self._target_score(x, y, cell, avoid_claimed=avoid_claimed)

                if score < best_score:
                    best_score = score
                    best_cell = cell

        return best_cell

    def build_dirty_cell_counts(self, passive_objects) -> np.ndarray:
        passive_objects = self._coerce_passive_objects(passive_objects)
        dirty_counts = np.zeros((self.grid_rows, self.grid_cols), dtype=np.int16)

        for obj in passive_objects:
            if isinstance(obj, Dirt):
                cell_x = int(math.floor(obj.centreX / self.cell_width)) % self.grid_cols
                cell_y = int(math.floor(obj.centreY / self.cell_height)) % self.grid_rows
                dirty_counts[cell_y, cell_x] += 1

        return dirty_counts

    def choose_nearest_dirty_cell(
        self,
        x: float,
        y: float,
        passive_objects,
        avoid_claimed: bool = True,
    ) -> Optional[Tuple[int, int]]:
        dirty_counts = self.build_dirty_cell_counts(passive_objects)

        best_cell = None
        best_score = float("inf")

        for cell_y in range(self.grid_rows):
            for cell_x in range(self.grid_cols):
                if dirty_counts[cell_y, cell_x] <= 0:
                    continue

                cell = (cell_x, cell_y)
                score = self._target_score(x, y, cell, avoid_claimed=avoid_claimed)

                # 对 dirty cell 给一点轻微优先权
                score -= 15.0

                if score < best_score:
                    best_score = score
                    best_cell = cell

        return best_cell

    def cell_still_has_dirt(
        self,
        cell: Tuple[int, int],
        passive_objects,
    ) -> bool:
        passive_objects = self._coerce_passive_objects(passive_objects)
        tx, ty = cell

        for obj in passive_objects:
            if isinstance(obj, Dirt):
                cell_x = int(math.floor(obj.centreX / self.cell_width)) % self.grid_cols
                cell_y = int(math.floor(obj.centreY / self.cell_height)) % self.grid_rows
                if (cell_x, cell_y) == (tx, ty):
                    return True
        return False

    def nearest_dirt_in_cell(
        self,
        x: float,
        y: float,
        cell: Tuple[int, int],
        passive_objects,
    ) -> Optional[Tuple[float, float]]:
        passive_objects = self._coerce_passive_objects(passive_objects)
        tx, ty = cell
        best_point = None
        best_dist = float("inf")

        for obj in passive_objects:
            if isinstance(obj, Dirt):
                cell_x = int(math.floor(obj.centreX / self.cell_width)) % self.grid_cols
                cell_y = int(math.floor(obj.centreY / self.cell_height)) % self.grid_rows
                if (cell_x, cell_y) != (tx, ty):
                    continue

                dist = math.hypot(x - obj.centreX, y - obj.centreY)
                if dist < best_dist:
                    best_dist = dist
                    best_point = (obj.centreX, obj.centreY)

        return best_point

    def any_dirt_remaining(self, passive_objects) -> bool:
        passive_objects = self._coerce_passive_objects(passive_objects)
        return any(isinstance(obj, Dirt) for obj in passive_objects)

    def any_unexplored_remaining(self) -> bool:
        return bool(np.any(self.map == 0))

    def all_work_completed(self, passive_objects) -> bool:
        return (not self.any_unexplored_remaining()) and (not self.any_dirt_remaining(passive_objects))

    def has_dirt_within_suction_range(
        self,
        x: float,
        y: float,
        passive_objects,
    ) -> bool:
        passive_objects = self._coerce_passive_objects(passive_objects)
        for obj in passive_objects:
            if isinstance(obj, Dirt):
                dist = math.hypot(x - obj.centreX, y - obj.centreY)
                if dist < self.config.ROBOT_BODY_RADIUS:
                    return True
        return False

    def target_region_has_dirt(self, passive_objects) -> bool:
        passive_objects = self._coerce_passive_objects(passive_objects)
        if self.target_cell is None:
            return False

        tx, ty = self.target_cell
        for obj in passive_objects:
            if isinstance(obj, Dirt):
                cell_x = int(math.floor(obj.centreX / self.cell_width)) % self.grid_cols
                cell_y = int(math.floor(obj.centreY / self.cell_height)) % self.grid_rows
                if (cell_x, cell_y) == (tx, ty):
                    return True
        return False

    def refresh_cleaning_target(
        self,
        x: float,
        y: float,
        passive_objects,
    ) -> None:
        passive_objects = self._coerce_passive_objects(passive_objects)
        self._prune_claims()

        if self.target_cell is not None:
            if self.target_kind == "dirty":
                if self.cell_still_has_dirt(self.target_cell, passive_objects):
                    Brain._claims[self.target_cell] = self.bot.name
                    return
                self._clear_target()
            elif self.target_kind == "unexplored":
                tx, ty = self.target_cell
                if self.map[ty, tx] == 0:
                    Brain._claims[self.target_cell] = self.bot.name
                    return
                self._clear_target()

        unexplored = self.choose_nearest_unexplored(x, y, avoid_claimed=True)
        if unexplored is not None:
            self._assign_target(unexplored, "unexplored")
            return

        dirty = self.choose_nearest_dirty_cell(x, y, passive_objects, avoid_claimed=True)
        if dirty is not None:
            self._assign_target(dirty, "dirty")
            return

        unexplored = self.choose_nearest_unexplored(x, y, avoid_claimed=False)
        if unexplored is not None:
            self._assign_target(unexplored, "unexplored")
            return

        dirty = self.choose_nearest_dirty_cell(x, y, passive_objects, avoid_claimed=False)
        if dirty is not None:
            self._assign_target(dirty, "dirty")
            return

        self._clear_target()

    def _select_or_refresh_target(
        self,
        x: float,
        y: float,
        passive_objects,
    ) -> None:
        self.refresh_cleaning_target(x, y, passive_objects)

    # -------------------------------------------------
    # Mode helpers
    # -------------------------------------------------
    def _is_at_charge_slot(self, x: float, y: float) -> bool:
        charge_target = getattr(self.bot, "charge_target", None)
        if charge_target is None:
            return False
        dx = x - charge_target[0]
        dy = y - charge_target[1]
        dist = math.hypot(dx, dy)
        return dist < self.config.TARGET_REACHED_DISTANCE * 1.25

    def _is_waiting_near_slot(self, x: float, y: float) -> bool:
        waiting_target = getattr(self.bot, "waiting_target", None)
        can_charge = getattr(self.bot, "can_charge", False)
        if can_charge or waiting_target is None:
            return False
        dx = x - waiting_target[0]
        dy = y - waiting_target[1]
        dist = math.hypot(dx, dy)
        return dist < self.config.TARGET_REACHED_DISTANCE * 1.2

    def update_mode(
        self,
        battery: int,
        charger_signal_sum: float,
        can_charge: bool,
        at_charge_slot: bool,
    ) -> None:
        if can_charge and battery < self.config.BATTERY_CAPACITY and (charger_signal_sum > 200 or at_charge_slot):
            self.mode = "charging"
        elif battery < self.config.LOW_BATTERY_THRESHOLD:
            self.mode = "seeking_charger"
        else:
            self.mode = "cleaning"

    def _goal_signature(self) -> Tuple:
        return (
            self.mode,
            self.target_cell,
            self.target_kind,
            getattr(self.bot, "can_charge", False),
            getattr(self.bot, "charge_target", None),
            getattr(self.bot, "waiting_target", None),
        )

    # -------------------------------------------------
    # Steering
    # -------------------------------------------------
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

    def _turn_left_cmd(self) -> Tuple[float, float]:
        return self.config.TURN_SPEED_SLOW, self.config.TURN_SPEED_FAST

    def _turn_right_cmd(self) -> Tuple[float, float]:
        return self.config.TURN_SPEED_FAST, self.config.TURN_SPEED_SLOW

    def _has_forward_intent(self, speed_left: float, speed_right: float) -> bool:
        return (speed_left + speed_right) / 2.0 > self.config.FORWARD_SPEED * 0.45

    def _dirt_stop_distance(self) -> float:
        return max(4.0, self.config.ROBOT_BODY_RADIUS * 0.25)

    # -------------------------------------------------
    # Fine planning grid
    # -------------------------------------------------
    def _invalidate_path(self) -> None:
        self.path_cells = []
        self.path_goal_key = None

    def _plan_cell_center(self, cell_x: int, cell_y: int) -> Tuple[float, float]:
        cx = cell_x * self.plan_cell_width + self.plan_cell_width / 2.0
        cy = cell_y * self.plan_cell_height + self.plan_cell_height / 2.0
        return cx, cy

    def _point_to_plan_cell(self, x: float, y: float) -> Tuple[int, int]:
        cx = int(math.floor(x / self.plan_cell_width))
        cy = int(math.floor(y / self.plan_cell_height))
        cx = max(0, min(self.plan_cols - 1, cx))
        cy = max(0, min(self.plan_rows - 1, cy))
        return cx, cy

    def _plan_cell_blocked(
        self,
        cell_x: int,
        cell_y: int,
        passive_objects,
    ) -> bool:
        passive_objects = self._coerce_passive_objects(passive_objects)

        px, py = self._plan_cell_center(cell_x, cell_y)
        clearance = float(getattr(self.config, "ROBOT_BODY_RADIUS", 30.0)) * 0.95

        for obj in passive_objects:
            if isinstance(obj, Obstacle):
                left, top, right, bottom = obj.get_bounds()
                if (
                    left - clearance <= px <= right + clearance
                    and top - clearance <= py <= bottom + clearance
                ):
                    return True
        return False

    def _build_blocked_grid(self, passive_objects) -> List[List[bool]]:
        passive_objects = self._coerce_passive_objects(passive_objects)

        blocked = [
            [False for _ in range(self.plan_cols)]
            for _ in range(self.plan_rows)
        ]

        for y in range(self.plan_rows):
            for x in range(self.plan_cols):
                blocked[y][x] = self._plan_cell_blocked(x, y, passive_objects)

        return blocked

    def _planner_neighbors(self, cell_x: int, cell_y: int) -> List[Tuple[int, int]]:
        result = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx = cell_x + dx
            ny = cell_y + dy
            if 0 <= nx < self.plan_cols and 0 <= ny < self.plan_rows:
                result.append((nx, ny))
        return result

    def _nearest_free_plan_cell(
        self,
        goal_cell: Tuple[int, int],
        blocked: List[List[bool]],
    ) -> Optional[Tuple[int, int]]:
        gx, gy = goal_cell
        if not blocked[gy][gx]:
            return goal_cell

        best_cell = None
        best_score = float("inf")

        for y in range(self.plan_rows):
            for x in range(self.plan_cols):
                if blocked[y][x]:
                    continue
                score = abs(x - gx) + abs(y - gy)
                if score < best_score:
                    best_score = score
                    best_cell = (x, y)

        return best_cell

    def _astar(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        blocked: List[List[bool]],
    ) -> Optional[List[Tuple[int, int]]]:
        def heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> int:
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        open_heap: List[Tuple[int, Tuple[int, int]]] = []
        heapq.heappush(open_heap, (0, start))

        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], int] = {start: 0}
        open_set = {start}

        while open_heap:
            _, current = heapq.heappop(open_heap)

            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            open_set.discard(current)

            for neighbor in self._planner_neighbors(current[0], current[1]):
                nx, ny = neighbor
                if blocked[ny][nx]:
                    continue

                tentative_g = g_score[current] + 1
                if tentative_g < g_score.get(neighbor, 10**9):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + heuristic(neighbor, goal)
                    if neighbor not in open_set:
                        heapq.heappush(open_heap, (f, neighbor))
                        open_set.add(neighbor)

        return None

    def _goal_key(
        self,
        goal_x: float,
        goal_y: float,
    ) -> Tuple:
        gx, gy = self._point_to_plan_cell(goal_x, goal_y)
        return (
            self.mode,
            gx,
            gy,
            self.target_cell,
            self.target_kind,
            getattr(self.bot, "can_charge", False),
            getattr(self.bot, "charge_target", None),
            getattr(self.bot, "waiting_target", None),
        )

    def _ensure_path(
        self,
        x: float,
        y: float,
        goal_x: float,
        goal_y: float,
        passive_objects,
    ) -> List[Tuple[int, int]]:
        passive_objects = self._coerce_passive_objects(passive_objects)

        start_cell = self._point_to_plan_cell(x, y)
        goal_cell = self._point_to_plan_cell(goal_x, goal_y)
        goal_key = self._goal_key(goal_x, goal_y)

        need_replan = False
        if not self.path_cells:
            need_replan = True
        elif self.path_goal_key != goal_key:
            need_replan = True
        else:
            if start_cell in self.path_cells:
                idx = self.path_cells.index(start_cell)
                if idx > 0:
                    self.path_cells = self.path_cells[idx:]
            else:
                need_replan = True

        if need_replan:
            blocked = self._build_blocked_grid(passive_objects)
            blocked[start_cell[1]][start_cell[0]] = False

            free_goal = self._nearest_free_plan_cell(goal_cell, blocked)
            if free_goal is None:
                self.path_cells = []
                self.path_goal_key = goal_key
                return self.path_cells

            path = self._astar(start_cell, free_goal, blocked)
            self.path_cells = path if path is not None else []
            self.path_goal_key = goal_key

        return self.path_cells

    def _steer_to_goal_via_path(
        self,
        x: float,
        y: float,
        theta: float,
        goal_x: float,
        goal_y: float,
        passive_objects,
        stop_distance: Optional[float] = None,
    ) -> Tuple[float, float]:
        passive_objects = self._coerce_passive_objects(passive_objects)

        if stop_distance is None:
            stop_distance = self.config.TARGET_REACHED_DISTANCE

        distance_to_goal = math.hypot(x - goal_x, y - goal_y)
        if distance_to_goal < stop_distance:
            self._invalidate_path()
            return 0.0, 0.0

        path = self._ensure_path(x, y, goal_x, goal_y, passive_objects)

        if not path:
            return -self.config.FORWARD_SPEED * 0.6, -self.config.FORWARD_SPEED * 0.6

        current_plan_cell = self._point_to_plan_cell(x, y)

        if current_plan_cell == path[-1]:
            return self.steer_to_point(x, y, theta, goal_x, goal_y)

        next_cell = path[1] if len(path) >= 2 else path[0]
        wx, wy = self._plan_cell_center(next_cell[0], next_cell[1])
        return self.steer_to_point(x, y, theta, wx, wy)

    # -------------------------------------------------
    # Recovery
    # -------------------------------------------------
    def _start_recovery(self) -> None:
        self.recovery_steps_remaining = self.recovery_total_steps
        self.recovery_turn_direction = random.choice([-1, 1])
        self.stuck_counter = 0
        self._release_claim()
        self._invalidate_path()

    def _run_recovery(self) -> Tuple[float, float]:
        if self.recovery_steps_remaining > 6:
            speed_left = -self.config.FORWARD_SPEED * 0.8
            speed_right = -self.config.FORWARD_SPEED * 0.8
        else:
            if self.recovery_turn_direction > 0:
                speed_left, speed_right = self._turn_right_cmd()
            else:
                speed_left, speed_right = self._turn_left_cmd()

        self.recovery_steps_remaining -= 1
        if self.recovery_steps_remaining <= 0:
            self.recovery_cooldown_steps = 14

        return speed_left, speed_right

    def _update_stuck_counter(
        self,
        x: float,
        y: float,
        goal_point: Optional[Tuple[float, float]],
        speed_left: float,
        speed_right: float,
        metrics: SimulationMetrics,
        is_exempt: bool,
    ) -> None:
        goal_signature = self._goal_signature()

        if metrics.dirt_collected > self.last_dirt_collected_seen:
            self.stuck_counter = 0
            self.last_dirt_collected_seen = metrics.dirt_collected
            self.prev_position = (x, y)
            self.prev_goal_signature = goal_signature
            if goal_point is not None:
                self.prev_goal_distance = math.hypot(x - goal_point[0], y - goal_point[1])
            else:
                self.prev_goal_distance = None
            return

        if self.prev_position is None:
            self.prev_position = (x, y)
            self.prev_goal_signature = goal_signature
            if goal_point is not None:
                self.prev_goal_distance = math.hypot(x - goal_point[0], y - goal_point[1])
            else:
                self.prev_goal_distance = None
            self.stuck_counter = 0
            return

        moved_dist = math.hypot(x - self.prev_position[0], y - self.prev_position[1])
        goal_distance = None if goal_point is None else math.hypot(x - goal_point[0], y - goal_point[1])

        same_goal = (goal_signature == self.prev_goal_signature)
        forward_intent = self._has_forward_intent(speed_left, speed_right)

        no_progress = False
        if goal_distance is not None and self.prev_goal_distance is not None:
            no_progress = goal_distance >= self.prev_goal_distance - 1.5

        if (
            is_exempt
            or self.recovery_steps_remaining > 0
            or self.recovery_cooldown_steps > 0
            or not same_goal
            or not forward_intent
        ):
            self.stuck_counter = 0
        elif moved_dist < 2.0 and no_progress:
            self.stuck_counter += 1
        else:
            self.stuck_counter = 0

        self.prev_position = (x, y)
        self.prev_goal_signature = goal_signature
        self.prev_goal_distance = goal_distance

    # -------------------------------------------------
    # Goal movement wrappers
    # -------------------------------------------------
    def _move_to_slot(
        self,
        x: float,
        y: float,
        theta: float,
        slot: Tuple[float, float],
        passive_objects,
    ) -> Tuple[float, float]:
        tx, ty = slot
        dist = math.hypot(x - tx, y - ty)
        if dist < self.config.TARGET_REACHED_DISTANCE:
            self._invalidate_path()
            return 0.0, 0.0
        return self._steer_to_goal_via_path(x, y, theta, tx, ty, passive_objects)

    def _return_to_charger_or_idle(
        self,
        x: float,
        y: float,
        theta: float,
        charger_l: float,
        charger_r: float,
        battery: int,
        passive_objects,
    ) -> Tuple[float, float]:
        charge_target = getattr(self.bot, "charge_target", None)
        waiting_target = getattr(self.bot, "waiting_target", None)
        can_charge = getattr(self.bot, "can_charge", False)

        if can_charge and charge_target is not None:
            return self._move_to_slot(x, y, theta, charge_target, passive_objects)

        if (not can_charge) and waiting_target is not None:
            return self._move_to_slot(x, y, theta, waiting_target, passive_objects)

        self._invalidate_path()

        if charger_l + charger_r > 200:
            return 0.0, 0.0

        if charger_r > charger_l:
            return 2.0, -2.0
        elif charger_l > charger_r:
            return -2.0, 2.0
        else:
            if battery < self.config.BATTERY_CAPACITY:
                return self.config.FORWARD_SPEED * 0.6, self.config.FORWARD_SPEED * 0.6
            return 0.0, 0.0

    # -------------------------------------------------
    # Main decision
    # -------------------------------------------------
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
        passive_objects,
    ) -> Tuple[float, float, Optional[float], Optional[float]]:
        del light_l, light_r, sl, sr

        passive_objects = self._coerce_passive_objects(passive_objects)
        self._last_passive_objects = passive_objects

        new_x = None
        new_y = None

        if self.recovery_cooldown_steps > 0:
            self.recovery_cooldown_steps -= 1

        can_charge = getattr(self.bot, "can_charge", False)
        at_charge_slot = self._is_at_charge_slot(x, y)
        charger_signal_sum = charger_l + charger_r

        self.update_mode(battery, charger_signal_sum, can_charge, at_charge_slot)

        goal_point: Optional[Tuple[float, float]] = None

        if self.mode == "charging":
            self._clear_target()
            speed_left = 0.0
            speed_right = 0.0
            self.stuck_counter = 0
            self.recovery_steps_remaining = 0
            self._invalidate_path()

        elif self.recovery_steps_remaining > 0:
            speed_left, speed_right = self._run_recovery()

        elif self.mode == "seeking_charger":
            self._clear_target()

            charge_target = getattr(self.bot, "charge_target", None)
            waiting_target = getattr(self.bot, "waiting_target", None)

            if can_charge and charge_target is not None:
                goal_point = charge_target
                speed_left, speed_right = self._move_to_slot(
                    x, y, theta, charge_target, passive_objects
                )
            elif waiting_target is not None:
                goal_point = waiting_target
                speed_left, speed_right = self._move_to_slot(
                    x, y, theta, waiting_target, passive_objects
                )
            else:
                self._invalidate_path()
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

        else:
            if self.all_work_completed(passive_objects):
                self._clear_target()
                speed_left, speed_right = self._return_to_charger_or_idle(
                    x, y, theta, charger_l, charger_r, battery, passive_objects
                )

            else:
                self._select_or_refresh_target(x, y, passive_objects)
                current_target = self.target_cell

                if current_target is not None:
                    target_x, target_y = self.cell_center(current_target[0], current_target[1])
                    goal_point = (target_x, target_y)
                    distance_to_target = math.hypot(x - target_x, y - target_y)

                    if (
                        self.target_kind == "dirty"
                        and distance_to_target < self.config.TARGET_REACHED_DISTANCE * 1.5
                        and self.target_region_has_dirt(passive_objects)
                    ):
                        if self.has_dirt_within_suction_range(x, y, passive_objects):
                            speed_left = 0.0
                            speed_right = 0.0
                            self._invalidate_path()
                        else:
                            dirt_point = self.nearest_dirt_in_cell(x, y, current_target, passive_objects)
                            if dirt_point is not None:
                                goal_point = dirt_point
                                speed_left, speed_right = self._steer_to_goal_via_path(
                                    x,
                                    y,
                                    theta,
                                    dirt_point[0],
                                    dirt_point[1],
                                    passive_objects,
                                    stop_distance=self._dirt_stop_distance(),
                                )
                            else:
                                speed_left, speed_right = self._steer_to_goal_via_path(
                                    x, y, theta, target_x, target_y, passive_objects
                                )

                    elif distance_to_target < self.config.TARGET_REACHED_DISTANCE:
                        self._clear_target()
                        self._invalidate_path()

                        self._select_or_refresh_target(x, y, passive_objects)
                        next_target = self.target_cell

                        if next_target is not None:
                            target_x, target_y = self.cell_center(next_target[0], next_target[1])
                            goal_point = (target_x, target_y)
                            speed_left, speed_right = self._steer_to_goal_via_path(
                                x, y, theta, target_x, target_y, passive_objects
                            )
                        else:
                            speed_left = self.config.FORWARD_SPEED * 0.5
                            speed_right = self.config.FORWARD_SPEED * 0.5
                    else:
                        speed_left, speed_right = self._steer_to_goal_via_path(
                            x, y, theta, target_x, target_y, passive_objects
                        )
                else:
                    self._invalidate_path()
                    speed_left = self.config.FORWARD_SPEED * 0.5
                    speed_right = self.config.FORWARD_SPEED * 0.5

        is_exempt = (
            self.mode == "charging"
            or self._is_waiting_near_slot(x, y)
            or (can_charge and at_charge_slot)
        )

        self._update_stuck_counter(
            x=x,
            y=y,
            goal_point=goal_point,
            speed_left=speed_left,
            speed_right=speed_right,
            metrics=metrics,
            is_exempt=is_exempt,
        )

        if (
            self.mode != "charging"
            and self.recovery_steps_remaining == 0
            and self.stuck_counter >= self.max_stuck_steps
        ):
            self._start_recovery()
            speed_left, speed_right = self._run_recovery()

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

        self.can_charge: bool = False
        self.charge_target: Optional[Tuple[float, float]] = None
        self.waiting_target: Optional[Tuple[float, float]] = None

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

    def _obj_xy(self, obj: PassiveObject) -> Tuple[float, float]:
        if hasattr(obj, "centreX") and hasattr(obj, "centreY"):
            return float(obj.centreX), float(obj.centreY)
        if hasattr(obj, "getLocation"):
            loc = obj.getLocation()
            if (
                isinstance(loc, tuple) and len(loc) == 2 and
                isinstance(loc[0], (int, float)) and isinstance(loc[1], (int, float))
            ):
                return float(loc[0]), float(loc[1])
        raise TypeError(f"Cannot extract numeric position from object: {obj!r}")

    def distance_to(self, obj: PassiveObject) -> float:
        xx, yy = self._obj_xy(obj)
        return math.sqrt((self.x - xx) ** 2 + (self.y - yy) ** 2)

    def _at_charge_target(self) -> bool:
        if self.charge_target is None:
            return False
        dx = self.x - self.charge_target[0]
        dy = self.y - self.charge_target[1]
        dist = math.hypot(dx, dy)
        return dist < self.config.TARGET_REACHED_DISTANCE * 1.25

    def sense_light(self, passive_objects: List[PassiveObject]) -> Tuple[float, float]:
        light_l = 0.0
        light_r = 0.0
        for obj in passive_objects:
            if isinstance(obj, Lamp):
                lx, ly = self._obj_xy(obj)
                distance_l = math.sqrt(
                    (lx - self.sensor_positions[0]) ** 2 + (ly - self.sensor_positions[1]) ** 2
                )
                distance_r = math.sqrt(
                    (lx - self.sensor_positions[2]) ** 2 + (ly - self.sensor_positions[3]) ** 2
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
                lx, ly = self._obj_xy(obj)
                distance_l = math.sqrt(
                    (lx - self.sensor_positions[0]) ** 2 + (ly - self.sensor_positions[1]) ** 2
                )
                distance_r = math.sqrt(
                    (lx - self.sensor_positions[2]) ** 2 + (ly - self.sensor_positions[3]) ** 2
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
            if (
                isinstance(obj, Charger)
                and self.can_charge
                and (
                    self.distance_to(obj) < self.config.CHARGING_DISTANCE
                    or self._at_charge_target()
                )
            ):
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