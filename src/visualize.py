import math
import tkinter as tk
from typing import Any, List

from src.config import SimulationConfig
from src.environment import Charger, Dirt, Lamp, Obstacle, PassiveObject, WiFiHub
from src.metrics import SimulationMetrics


class Visualizer:
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.window = tk.Tk()
        self.window.title("Multi-Robot Cleaning Simulation")
        self.window.resizable(False, False)

        self.canvas = tk.Canvas(
            self.window,
            width=self.config.WINDOW_WIDTH,
            height=self.config.WINDOW_HEIGHT,
        )
        self.canvas.pack()

    def get_canvas(self) -> tk.Canvas:
        return self.canvas

    def mainloop(self) -> None:
        self.window.mainloop()

    def clear_dynamic_layers(self) -> None:
        self.canvas.delete("map")
        self.canvas.delete("target")
        self.canvas.delete("status")
        self.canvas.delete("metrics")

    def clear_environment_layer(self) -> None:
        self.canvas.delete("environment")

    def draw_environment(self, passive_objects: List[PassiveObject]) -> None:
        self.clear_environment_layer()

        # Obstacles first
        for obj in passive_objects:
            if isinstance(obj, Obstacle):
                left = obj.centreX - obj.width / 2.0
                top = obj.centreY - obj.height / 2.0
                right = obj.centreX + obj.width / 2.0
                bottom = obj.centreY + obj.height / 2.0

                self.canvas.create_rectangle(
                    left, top, right, bottom,
                    fill="dim gray",
                    outline="black",
                    tags=(obj.name, "environment"),
                )

        for obj in passive_objects:
            if isinstance(obj, Dirt):
                self.canvas.create_oval(
                    obj.centreX - 1, obj.centreY - 1,
                    obj.centreX + 1, obj.centreY + 1,
                    fill="grey",
                    tags=(obj.name, "environment"),
                )

            elif isinstance(obj, Charger):
                self.canvas.create_oval(
                    obj.centreX - 10, obj.centreY - 10,
                    obj.centreX + 10, obj.centreY + 10,
                    fill="red",
                    tags=(obj.name, "environment"),
                )

            elif isinstance(obj, Lamp):
                self.canvas.create_oval(
                    obj.centreX - 10, obj.centreY - 10,
                    obj.centreX + 10, obj.centreY + 10,
                    fill="yellow",
                    tags=(obj.name, "environment"),
                )

            elif isinstance(obj, WiFiHub):
                self.canvas.create_oval(
                    obj.centreX - 10, obj.centreY - 10,
                    obj.centreX + 10, obj.centreY + 10,
                    fill="purple",
                    tags=(obj.name, "environment"),
                )

    def draw_map(self, bot: Any) -> None:
        if not self.config.SHOW_MAP:
            return

        explored_map = getattr(bot, "explored_map", None)
        if explored_map is None:
            return

        for cell_y in range(self.config.GRID_ROWS):
            for cell_x in range(self.config.GRID_COLS):
                if explored_map[cell_y, cell_x] == 1:
                    x1 = cell_x * self.config.CELL_WIDTH
                    y1 = cell_y * self.config.CELL_HEIGHT
                    x2 = x1 + self.config.CELL_WIDTH
                    y2 = y1 + self.config.CELL_HEIGHT

                    self.canvas.create_rectangle(
                        x1, y1, x2, y2,
                        fill="pink",
                        width=0,
                        tags="map",
                    )

        self.canvas.tag_lower("map")

    def draw_target(self, bot: Any) -> None:
        if not self.config.SHOW_TARGET:
            return

        target_cell = getattr(bot, "target_cell", None)
        if target_cell is None:
            return

        cell_x, cell_y = target_cell
        target_x = cell_x * self.config.CELL_WIDTH + self.config.CELL_WIDTH / 2.0
        target_y = cell_y * self.config.CELL_HEIGHT + self.config.CELL_HEIGHT / 2.0

        r = 8
        self.canvas.create_oval(
            target_x - r, target_y - r,
            target_x + r, target_y + r,
            outline="red",
            width=2,
            tags="target",
        )

    def draw_bot(self, bot: Any) -> None:
        self.canvas.delete(bot.name)

        points = [
            (bot.x + 30 * math.sin(bot.theta)) - 30 * math.sin((math.pi / 2.0) - bot.theta),
            (bot.y - 30 * math.cos(bot.theta)) - 30 * math.cos((math.pi / 2.0) - bot.theta),
            (bot.x - 30 * math.sin(bot.theta)) - 30 * math.sin((math.pi / 2.0) - bot.theta),
            (bot.y + 30 * math.cos(bot.theta)) - 30 * math.cos((math.pi / 2.0) - bot.theta),
            (bot.x - 30 * math.sin(bot.theta)) + 30 * math.sin((math.pi / 2.0) - bot.theta),
            (bot.y + 30 * math.cos(bot.theta)) + 30 * math.cos((math.pi / 2.0) - bot.theta),
            (bot.x + 30 * math.sin(bot.theta)) + 30 * math.sin((math.pi / 2.0) - bot.theta),
            (bot.y - 30 * math.cos(bot.theta)) + 30 * math.cos((math.pi / 2.0) - bot.theta),
        ]

        self.canvas.create_polygon(points, fill="blue", tags=bot.name)

        if hasattr(bot, "update_sensor_positions"):
            bot.update_sensor_positions()

        centre_x = bot.x
        centre_y = bot.y
        self.canvas.create_oval(
            centre_x - 16, centre_y - 16,
            centre_x + 16, centre_y + 16,
            fill="gold",
            tags=bot.name,
        )

        self.canvas.create_text(
            bot.x, bot.y,
            text=str(getattr(bot, "battery", "")),
            tags=bot.name,
        )

        wheel1_x = bot.x - 30 * math.sin(bot.theta)
        wheel1_y = bot.y + 30 * math.cos(bot.theta)
        self.canvas.create_oval(
            wheel1_x - 3, wheel1_y - 3,
            wheel1_x + 3, wheel1_y + 3,
            fill="red",
            tags=bot.name,
        )

        wheel2_x = bot.x + 30 * math.sin(bot.theta)
        wheel2_y = bot.y - 30 * math.cos(bot.theta)
        self.canvas.create_oval(
            wheel2_x - 3, wheel2_y - 3,
            wheel2_x + 3, wheel2_y + 3,
            fill="green",
            tags=bot.name,
        )

        sensor_positions = getattr(bot, "sensor_positions", None)
        if sensor_positions is not None and len(sensor_positions) == 4:
            sensor1_x = sensor_positions[0]
            sensor1_y = sensor_positions[1]
            sensor2_x = sensor_positions[2]
            sensor2_y = sensor_positions[3]

            self.canvas.create_oval(
                sensor1_x - 3, sensor1_y - 3,
                sensor1_x + 3, sensor1_y + 3,
                fill="yellow",
                tags=bot.name,
            )
            self.canvas.create_oval(
                sensor2_x - 3, sensor2_y - 3,
                sensor2_x + 3, sensor2_y + 3,
                fill="yellow",
                tags=bot.name,
            )

    def draw_status(self, bot: Any, metrics: SimulationMetrics) -> None:
        if not self.config.SHOW_STATUS_TEXT:
            return

        target_cell = getattr(bot, "target_cell", None)
        target_text = "None" if target_cell is None else f"{target_cell}"

        target_kind = getattr(bot, "target_kind", None)
        target_kind_text = "None" if target_kind is None else str(target_kind)

        mode = getattr(bot, "mode", "unknown")
        battery = getattr(bot, "battery", "unknown")

        lines = [
            f"Mode: {mode}",
            f"Target: {target_text}",
            f"Target kind: {target_kind_text}",
            f"Battery: {battery}",
            f"Steps: {metrics.steps}",
            f"Dirt collected: {metrics.dirt_collected}",
            f"Remaining dirt: {metrics.remaining_dirt}",
            f"Coverage: {metrics.coverage:.3f}",
            f"Redundant visits: {metrics.redundant_visits}",
        ]

        x = 20
        y = 20
        line_gap = 20

        for i, line in enumerate(lines):
            self.canvas.create_text(
                x,
                y + i * line_gap,
                anchor="w",
                text=line,
                tags="status",
            )

    def render(self, bots: List[Any], passive_objects: List[PassiveObject], metrics: SimulationMetrics) -> None:
        self.clear_dynamic_layers()
        self.draw_environment(passive_objects)

        for bot in bots:
            self.draw_map(bot)
            self.draw_target(bot)

        for bot in bots:
            self.draw_bot(bot)

        if bots:
            self.draw_status(bots[0], metrics)