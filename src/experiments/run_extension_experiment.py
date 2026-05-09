from pathlib import Path
import sys

# 允许直接运行本文件（不用 python -m）
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SimulationConfig
from src.experiments.run_experiment import run_batch_experiments, print_summary, save_results_to_files

def main():
    # 扩展实验配置
    strategies = ["baseline", "zone_based", "shared_map", "pheromone_based"]

    # 环境条件组合
    env_conditions = [
        ("simple", "uniform"),
        ("simple", "clustered"),
        ("complex", "uniform"),
        ("complex", "clustered"),
    ]

    # 固定机器人数量
    num_robots = 8

    all_results = []

    for room_complexity, dirt_distribution in env_conditions:
        for strategy in strategies:
            print(f"\n====================================")
            print(f"Testing {strategy} with {num_robots} robots")
            print(f"Environment: {room_complexity} + {dirt_distribution}")
            print(f"====================================")

            # 创建配置
            config = SimulationConfig()
            config.AGENT_STRATEGY = strategy
            config.NUM_ROBOTS = num_robots
            config.ROOM_COMPLEXITY = room_complexity
            config.DIRT_DISTRIBUTION = dirt_distribution
            config.MAX_STEPS = 5000
            config.NUM_EXPERIMENT_RUNS = 10

            # 运行实验
            results = run_batch_experiments(config)
            all_results.extend(results)

            # 打印摘要
            print(f"\n=== Summary for {strategy} with {num_robots} robots ===")
            print_summary(results)

            # 保存当前实验的结果
            save_results_to_files(results, config, is_extension=True)

    # 保存所有结果的汇总
    print(f"\n====================================")
    print(f"Saving all results summary")
    print(f"====================================")

    # 使用最后一个配置作为汇总配置（环境条件会从结果中获取）
    summary_config = SimulationConfig()
    summary_config.MAX_STEPS = 5000
    summary_config.NUM_EXPERIMENT_RUNS = 10

    # 保存所有结果
    save_results_to_files(all_results, summary_config, is_extension=True)

if __name__ == "__main__":
    main()