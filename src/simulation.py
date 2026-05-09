import importlib
import math
import random
from typing import Dict, List, Optional, Type

import numpy as np

from src.config import SimulationConfig
from src.environment import Charger, Environment, Obstacle
from src.metrics import SimulationMetrics
from src.visualize import Visualizer


class Simulation:
    def __init__(self, config: SimulationConfig, seed: Optional[int] = None):
        self.config = config

        actual_seed = self.config.RANDOM_SEED if seed is None else seed
        self.seed = actual_seed  # 保存seed作为实例变量
        if actual_seed is not None:
            random.seed(actual_seed)
            np.random.seed(actual_seed)

        self.BotClass = self._load_bot_class()

        self.visualizer = Visualizer(config)
        self.environment = Environment(config)
        self.metrics = SimulationMetrics()

        self.bots: List = []
        self.is_running = True

        # Charger control
        self.charger_capacity = getattr(self.config, "CHARGER_CAPACITY", 4)
        self.charger_release_ratio = getattr(self.config, "CHARGER_RELEASE_RATIO", 0.95)

        # charger_name -> ordered queue of bot names
        self.charger_queues: Dict[str, List[str]] = {}

        # Physical collision
        self.safe_robot_distance = self.config.ROBOT_BODY_RADIUS * 2.0 + 6.0
        self.charge_slot_radius = self.config.CHARGING_DISTANCE * 0.70
        self.waiting_slot_radius = self.config.CHARGING_DISTANCE * 2.80

        self._setup()

    def _load_bot_class(self) -> Type:
        strategy_name = getattr(self.config, "AGENT_STRATEGY", "baseline")

        strategy_module_map = {
            "baseline": "src.strategies.baseline_agent",
            "improved_v1": "src.strategies.improved_v1_agent",
            "improved_v2": "src.strategies.improved_v2_agent",
            "zone_based": "src.strategies.zone_based_agent",
            "shared_map": "src.strategies.shared_map_agent",
            "pheromone_based": "src.strategies.pheromone_based_agent",
        }

        if strategy_name not in strategy_module_map:
            raise ValueError(
                f"Unknown AGENT_STRATEGY='{strategy_name}'. "
                f"Supported: {list(strategy_module_map.keys())}"
            )

        module = importlib.import_module(strategy_module_map[strategy_name])

        if not hasattr(module, "Bot"):
            raise ImportError(
                f"Strategy module '{strategy_module_map[strategy_name]}' "
                f"does not define a Bot class."
            )

        return module.Bot

    def _setup(self) -> None:
        self.environment.create_default_environment()

        self.bots = [
            self.BotClass(name=f"Bot{i}", config=self.config)
            for i in range(self.config.NUM_ROBOTS)
        ]

        # Shared charger-related fields
        for bot in self.bots:
            bot.can_charge = False
            bot.charge_target = None
            bot.waiting_target = None

        passive_objects = self.environment.get_passive_objects()

        # Make sure bots do not start inside obstacles / overlapping
        self._resolve_obstacle_collisions(passive_objects, iterations=8)
        self._resolve_robot_overlaps(iterations=20)
        self._resolve_obstacle_collisions(passive_objects, iterations=8)

        initial_dirt = len(self.environment.get_dirt())
        self.metrics.initial_dirt = initial_dirt
        self.metrics.remaining_dirt = initial_dirt

        self.visualizer.render(
            bots=self.bots,
            passive_objects=self.environment.get_passive_objects(),
            metrics=self.metrics,
        )

    def _get_chargers(self, passive_objects):
        return [obj for obj in passive_objects if isinstance(obj, Charger)]

    def _get_obstacles(self, passive_objects):
        return [obj for obj in passive_objects if isinstance(obj, Obstacle)]

    def _get_bot_by_name(self, name: str):
        for bot in self.bots:
            if bot.name == name:
                return bot
        return None

    def _nearest_charger_for_bot(self, bot, chargers):
        if not chargers:
            return None
        return min(chargers, key=lambda c: bot.distance_to(c))

    def _bot_should_join_queue(self, bot) -> bool:
        return bot.battery < self.config.LOW_BATTERY_THRESHOLD

    def _build_charge_slots(self, charger: Charger, n_slots: int):
        slots = []
        for i in range(n_slots):
            angle = 2.0 * math.pi * i / n_slots
            x = charger.centreX + self.charge_slot_radius * math.cos(angle)
            y = charger.centreY + self.charge_slot_radius * math.sin(angle)

            x = max(0, min(self.config.WINDOW_WIDTH, x))
            y = max(0, min(self.config.WINDOW_HEIGHT, y))
            slots.append((x, y))

        return slots

    def _build_waiting_slots(self, charger: Charger, n_slots: int = 8):
        slots = []
        for i in range(n_slots):
            angle = 2.0 * math.pi * i / n_slots
            x = charger.centreX + self.waiting_slot_radius * math.cos(angle)
            y = charger.centreY + self.waiting_slot_radius * math.sin(angle)

            x = max(0, min(self.config.WINDOW_WIDTH, x))
            y = max(0, min(self.config.WINDOW_HEIGHT, y))
            slots.append((x, y))

        return slots

    def _update_charger_queues(self, passive_objects) -> None:
        chargers = self._get_chargers(passive_objects)

        for bot in self.bots:
            bot.can_charge = False
            bot.charge_target = None
            bot.waiting_target = None

        if not chargers:
            return

        charger_to_candidates: Dict[str, List] = {charger.name: [] for charger in chargers}

        for bot in self.bots:
            charger = self._nearest_charger_for_bot(bot, chargers)
            if charger is not None:
                charger_to_candidates[charger.name].append(bot)

        for charger in chargers:
            queue = self.charger_queues.get(charger.name, [])

            filtered_queue: List[str] = []
            for name in queue:
                bot = self._get_bot_by_name(name)
                if bot is None:
                    continue
                if bot not in charger_to_candidates[charger.name]:
                    continue
                if bot.battery >= self.config.BATTERY_CAPACITY * self.charger_release_ratio:
                    continue
                filtered_queue.append(name)

            queue = filtered_queue

            new_candidates = []
            for bot in charger_to_candidates[charger.name]:
                if bot.name in queue:
                    continue
                if self._bot_should_join_queue(bot):
                    new_candidates.append(bot)

            new_candidates.sort(key=lambda b: (b.battery, b.distance_to(charger)))

            for bot in new_candidates:
                queue.append(bot.name)

            self.charger_queues[charger.name] = queue

            owners = queue[: self.charger_capacity]
            waiters = queue[self.charger_capacity :]

            charge_slots = self._build_charge_slots(charger, self.charger_capacity)
            waiting_slots = self._build_waiting_slots(
                charger,
                n_slots=max(8, len(waiters) + self.charger_capacity)
            )

            for idx, name in enumerate(owners):
                bot = self._get_bot_by_name(name)
                if bot is not None:
                    bot.can_charge = True
                    bot.charge_target = charge_slots[idx]
                    bot.waiting_target = None

            for idx, name in enumerate(waiters):
                bot = self._get_bot_by_name(name)
                if bot is not None:
                    bot.can_charge = False
                    bot.charge_target = None
                    bot.waiting_target = waiting_slots[idx % len(waiting_slots)]

    def _is_protected_charging_bot(self, bot) -> bool:
        if getattr(bot, "mode", None) == "charging":
            return True

        if not getattr(bot, "can_charge", False):
            return False

        charge_target = getattr(bot, "charge_target", None)
        if charge_target is None:
            return False

        dx = bot.x - charge_target[0]
        dy = bot.y - charge_target[1]
        dist = math.hypot(dx, dy)

        return dist < self.config.TARGET_REACHED_DISTANCE

    def _resolve_robot_overlaps(self, iterations: int = 4) -> None:
        if len(self.bots) < 2:
            return

        for _ in range(iterations):
            moved_any = False

            for i in range(len(self.bots)):
                for j in range(i + 1, len(self.bots)):
                    b1 = self.bots[i]
                    b2 = self.bots[j]

                    dx = b2.x - b1.x
                    dy = b2.y - b1.y
                    dist = math.hypot(dx, dy)

                    if dist < 1e-6:
                        angle = random.uniform(0, 2 * math.pi)
                        dx = math.cos(angle)
                        dy = math.sin(angle)
                        dist = 1e-6

                    if dist < self.safe_robot_distance:
                        overlap = self.safe_robot_distance - dist
                        ux = dx / dist
                        uy = dy / dist

                        p1 = self._is_protected_charging_bot(b1)
                        p2 = self._is_protected_charging_bot(b2)

                        if p1 and not p2:
                            b2.x += ux * overlap
                            b2.y += uy * overlap
                            b2.sl *= 0.6
                            b2.sr *= 0.6

                        elif p2 and not p1:
                            b1.x -= ux * overlap
                            b1.y -= uy * overlap
                            b1.sl *= 0.6
                            b1.sr *= 0.6

                        else:
                            shift = overlap / 2.0
                            b1.x -= ux * shift
                            b1.y -= uy * shift
                            b2.x += ux * shift
                            b2.y += uy * shift

                            b1.sl *= 0.7
                            b1.sr *= 0.7
                            b2.sl *= 0.7
                            b2.sr *= 0.7

                        b1.x = max(0, min(self.config.WINDOW_WIDTH, b1.x))
                        b1.y = max(0, min(self.config.WINDOW_HEIGHT, b1.y))
                        b2.x = max(0, min(self.config.WINDOW_WIDTH, b2.x))
                        b2.y = max(0, min(self.config.WINDOW_HEIGHT, b2.y))

                        moved_any = True

            if not moved_any:
                break

    def _resolve_obstacle_collisions(self, passive_objects, iterations: int = 2) -> None:
        obstacles = self._get_obstacles(passive_objects)
        if not obstacles:
            return

        radius = self.config.ROBOT_BODY_RADIUS

        for _ in range(iterations):
            moved_any = False

            for bot in self.bots:
                for obstacle in obstacles:
                    left, top, right, bottom = obstacle.get_bounds()

                    inside_x = left <= bot.x <= right
                    inside_y = top <= bot.y <= bottom

                    if inside_x and inside_y:
                        # bot centre is inside obstacle: push to nearest edge
                        dist_left = abs(bot.x - left)
                        dist_right = abs(right - bot.x)
                        dist_top = abs(bot.y - top)
                        dist_bottom = abs(bottom - bot.y)

                        min_dist = min(dist_left, dist_right, dist_top, dist_bottom)

                        if min_dist == dist_left:
                            bot.x = left - radius
                        elif min_dist == dist_right:
                            bot.x = right + radius
                        elif min_dist == dist_top:
                            bot.y = top - radius
                        else:
                            bot.y = bottom + radius

                        bot.sl *= 0.6
                        bot.sr *= 0.6
                        moved_any = True
                        continue

                    nearest_x = min(max(bot.x, left), right)
                    nearest_y = min(max(bot.y, top), bottom)

                    dx = bot.x - nearest_x
                    dy = bot.y - nearest_y
                    dist = math.hypot(dx, dy)

                    if dist < radius and dist > 1e-6:
                        overlap = radius - dist
                        ux = dx / dist
                        uy = dy / dist

                        bot.x += ux * overlap
                        bot.y += uy * overlap
                        bot.sl *= 0.7
                        bot.sr *= 0.7
                        moved_any = True

                    bot.x = max(radius, min(self.config.WINDOW_WIDTH - radius, bot.x))
                    bot.y = max(radius, min(self.config.WINDOW_HEIGHT - radius, bot.y))

            if not moved_any:
                break

    def step(self, schedule_next: bool = True, render: bool = True) -> None:
        if not self.is_running:
            return

        passive_objects = self.environment.get_passive_objects()

        # 1. Update stable charger queue / slots
        self._update_charger_queues(passive_objects)

        # 2. Let bots decide and move by themselves
        for bot in self.bots:
            bot.update_sensor_positions()

            bot.think_and_act(
                passive_objects=passive_objects,
                metrics=self.metrics,
            )

            bot.update(
                passive_objects=passive_objects,
                dt=self.config.DT,
                metrics=self.metrics,
            )

            self.metrics.total_robot_steps += 1

        # 3. Physical handling
        self._resolve_obstacle_collisions(passive_objects, iterations=3)
        self._resolve_robot_overlaps(iterations=6)
        self._resolve_obstacle_collisions(passive_objects, iterations=3)

        # 4. Dirt collection
        for bot in self.bots:
            collected_names = bot.collect_dirt(
                passive_objects=self.environment.get_passive_objects(),
                metrics=self.metrics,
            )
            self.environment.remove_dirt_by_names(collected_names)

        self.metrics.steps += 1
        self.metrics.remaining_dirt = len(self.environment.get_dirt())

        self._check_termination()

        if render:
            self.visualizer.render(
                bots=self.bots,
                passive_objects=self.environment.get_passive_objects(),
                metrics=self.metrics,
            )

        if schedule_next and self.is_running:
            self.visualizer.get_canvas().after(
                self.config.GUI_DELAY_MS,
                self.step,
            )

    def _check_termination(self) -> None:
        termination_mode = getattr(self.config, "TERMINATION_MODE", "cleaning")

        if termination_mode == "cleaning":
            if self.metrics.remaining_dirt == 0:
                self.metrics.success = True
                self.metrics.termination_reason = "all_dirt_collected"
                self.is_running = False
                return

        elif termination_mode == "coverage":
            if self.metrics.coverage >= 1.0:
                self.metrics.success = True
                self.metrics.termination_reason = "full_coverage"
                self.is_running = False
                return

        elif termination_mode == "either":
            if self.metrics.remaining_dirt == 0:
                self.metrics.success = True
                self.metrics.termination_reason = "all_dirt_collected"
                self.is_running = False
                return

            if self.metrics.coverage >= 1.0:
                self.metrics.success = True
                self.metrics.termination_reason = "full_coverage"
                self.is_running = False
                return

        else:
            raise ValueError(
                f"Unknown TERMINATION_MODE='{termination_mode}'. "
                f"Supported: cleaning / coverage / either"
            )

        if self.metrics.steps >= self.config.MAX_STEPS:
            self.metrics.success = False
            self.metrics.termination_reason = "max_steps"
            self.is_running = False

    def run(self) -> None:
        self.visualizer.get_canvas().after(self.config.GUI_DELAY_MS, self.step)
        self.visualizer.mainloop()

    def run_headless(self) -> dict:
        self.visualizer.window.withdraw()

        while self.is_running:
            self.step(schedule_next=False, render=False)

        result = self.metrics.to_dict()
        result["num_robots"] = self.config.NUM_ROBOTS
        result["strategy"] = self.config.AGENT_STRATEGY
        result["seed"] = self.seed
        result["room_complexity"] = self.config.ROOM_COMPLEXITY
        result["dirt_distribution"] = self.config.DIRT_DISTRIBUTION
        return result