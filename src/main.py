from pathlib import Path
import sys

# 允许直接运行本文件（不用 python -m）
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SimulationConfig
from src.simulation import Simulation


def main():
    config = SimulationConfig()
    simulation = Simulation(config)
    simulation.run()


if __name__ == "__main__":
    main()