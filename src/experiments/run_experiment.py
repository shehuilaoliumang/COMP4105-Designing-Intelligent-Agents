from pathlib import Path
import sys
import os
import csv
import pandas as pd
from datetime import datetime

# 允许直接运行本文件（不用 python -m）
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SimulationConfig
from src.simulation import Simulation


def run_batch_experiments(config: SimulationConfig):
    results = []

    for i in range(config.NUM_EXPERIMENT_RUNS):
        seed = config.RANDOM_SEED + i if config.RANDOM_SEED is not None else None

        print(f"\n=== Run {i + 1} / {config.NUM_EXPERIMENT_RUNS} | seed={seed} ===")

        sim = Simulation(config, seed=seed)
        result = sim.run_headless()
        print(result)
        results.append(result)

    return results


def print_summary(results):
    if not results:
        print("No results.")
        return

    avg_dirt = sum(r["dirt_collected"] for r in results) / len(results)
    avg_remaining = sum(r["remaining_dirt"] for r in results) / len(results)
    avg_charging = sum(r["charging_events"] for r in results) / len(results)
    avg_coverage = sum(r["coverage"] for r in results) / len(results)

    best_run = max(results, key=lambda r: r["dirt_collected"])
    worst_run = min(results, key=lambda r: r["dirt_collected"])

    print("\n=== Summary ===")
    print(f"Runs: {len(results)}")
    print(f"Average dirt_collected: {avg_dirt:.2f}")
    print(f"Average remaining_dirt: {avg_remaining:.2f}")
    print(f"Average charging_events: {avg_charging:.2f}")
    print(f"Average coverage: {avg_coverage:.3f}")
    print(f"Best dirt_collected: {best_run['dirt_collected']}")
    print(f"Worst dirt_collected: {worst_run['dirt_collected']}")


def save_results_to_files(results, config, is_extension=False):
    # 使用results目录（小写）
    result_dir = os.path.join(PROJECT_ROOT, "results")
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    # 检查是否包含多个策略或机器人数量
    strategies = set()
    robot_counts = set()
    for result in results:
        strategies.add(result.get("strategy", config.AGENT_STRATEGY))
        robot_counts.add(result.get("num_robots", config.NUM_ROBOTS))

    # 按策略类型创建子文件夹
    for strategy in strategies:
        strategy_dir = os.path.join(result_dir, strategy)
        if not os.path.exists(strategy_dir):
            os.makedirs(strategy_dir)

    # 生成文件名
    # 从第一个结果中获取环境条件（如果有结果）
    room_complexity = config.ROOM_COMPLEXITY
    dirt_distribution = config.DIRT_DISTRIBUTION
    if results:
        room_complexity = results[0].get("room_complexity", room_complexity)
        dirt_distribution = results[0].get("dirt_distribution", dirt_distribution)
    
    # 检查是否所有结果都使用相同的策略和机器人数量
    same_strategy = all(r.get("strategy", config.AGENT_STRATEGY) == results[0].get("strategy", config.AGENT_STRATEGY) for r in results) if results else True
    same_robot_count = all(r.get("num_robots", config.NUM_ROBOTS) == results[0].get("num_robots", config.NUM_ROBOTS) for r in results) if results else True
    
    # 构建文件名
    if results and same_strategy and same_robot_count:
        # 单个策略和机器人数量的情况
        strategy = results[0].get("strategy", config.AGENT_STRATEGY)
        num_robots = results[0].get("num_robots", config.NUM_ROBOTS)
        # 单个文件命名保持默认，与主实验一致
        base_filename = f"{strategy}-{num_robots}-{room_complexity}-{dirt_distribution}"
        strategy_dir = os.path.join(result_dir, strategy)
        if not os.path.exists(strategy_dir):
            os.makedirs(strategy_dir)
        csv_path = os.path.join(strategy_dir, f"{base_filename}.csv")
        xlsx_path = os.path.join(strategy_dir, f"{base_filename}.xlsx")
    else:
        # 多个策略或机器人数量的情况（汇总）
        if is_extension:
            # 扩展实验的汇总文件
            base_filename = f"all-results-extension"
        else:
            # 主实验的汇总文件
            base_filename = f"all-results-{room_complexity}-{dirt_distribution}"
        csv_path = os.path.join(result_dir, f"{base_filename}.csv")
        xlsx_path = os.path.join(result_dir, f"{base_filename}.xlsx")

    # 准备数据
    data = []
    for result in results:
        row = {
            "strategy": result.get("strategy", config.AGENT_STRATEGY),
            "num_robots": result.get("num_robots", config.NUM_ROBOTS),
            "seed": result.get("seed", None),
            "dirt_collected": result.get("dirt_collected", 0),
            "remaining_dirt": result.get("remaining_dirt", 0),
            "charging_events": result.get("charging_events", 0),
            "depleted_robots": result.get("depleted_robots", 0),
            "coverage": result.get("coverage", 0.0),
            "steps": result.get("steps", 0),
            "success": result.get("success", False),
            "termination_reason": result.get("termination_reason", ""),
            "room_complexity": result.get("room_complexity", config.ROOM_COMPLEXITY),
            "dirt_distribution": result.get("dirt_distribution", config.DIRT_DISTRIBUTION),
            "max_steps": config.MAX_STEPS,
            "number_of_runs": config.NUM_EXPERIMENT_RUNS
        }
        data.append(row)

    # 生成汇总数据
    summary_data = []
    # 按策略、机器人数量、房间复杂度和灰尘分布分组
    groups = {}
    for result in results:
        strategy = result.get("strategy", config.AGENT_STRATEGY)
        num_robots = result.get("num_robots", config.NUM_ROBOTS)
        room_complexity = result.get("room_complexity", config.ROOM_COMPLEXITY)
        dirt_distribution = result.get("dirt_distribution", config.DIRT_DISTRIBUTION)
        key = (strategy, num_robots, room_complexity, dirt_distribution)
        if key not in groups:
            groups[key] = []
        groups[key].append(result)

    # 计算每组的平均值
    for (strategy, num_robots, room_complexity, dirt_distribution), group_results in groups.items():
        if group_results:
            avg_dirt = sum(r.get("dirt_collected", 0) for r in group_results) / len(group_results)
            avg_remaining = sum(r.get("remaining_dirt", 0) for r in group_results) / len(group_results)
            avg_charging = sum(r.get("charging_events", 0) for r in group_results) / len(group_results)
            avg_depleted = sum(r.get("depleted_robots", 0) for r in group_results) / len(group_results)
            avg_coverage = sum(r.get("coverage", 0.0) for r in group_results) / len(group_results)
            avg_steps = sum(r.get("steps", 0) for r in group_results) / len(group_results)
            success_rate = sum(1 for r in group_results if r.get("success", False)) / len(group_results)

            summary_row = {
                "strategy": strategy,
                "num_robots": num_robots,
                "room_complexity": room_complexity,
                "dirt_distribution": dirt_distribution,
                "avg_dirt_collected": avg_dirt,
                "avg_remaining_dirt": avg_remaining,
                "avg_charging_events": avg_charging,
                "avg_depleted_robots": avg_depleted,
                "avg_coverage": avg_coverage,
                "avg_steps": avg_steps,
                "success_rate": success_rate,
                "max_steps": config.MAX_STEPS,
                "number_of_runs": config.NUM_EXPERIMENT_RUNS
            }
            summary_data.append(summary_row)

    # 保存为CSV（合并详细数据和汇总数据）
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as csvfile:
        # 写入详细数据
        if data:
            fieldnames = data[0].keys()
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)
            
            # 添加空行
            csvfile.write('\n')
        
        # 写入汇总数据
        if summary_data:
            summary_fieldnames = summary_data[0].keys()
            writer = csv.DictWriter(csvfile, fieldnames=summary_fieldnames)
            writer.writeheader()
            writer.writerows(summary_data)
    print(f"\nResults saved to CSV: {csv_path}")
    
    # 保存为XLSX
    try:
        # 创建DataFrame
        df = pd.DataFrame(data)
        summary_df = pd.DataFrame(summary_data)
        
        # 创建Excel writer
        with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
            # 写入详细数据
            if not df.empty:
                df.to_excel(writer, sheet_name='Detailed Results', index=False)
            # 写入汇总数据
            if not summary_df.empty:
                summary_df.to_excel(writer, sheet_name='Summary', index=False)
        print(f"Results saved to XLSX: {xlsx_path}")
    except ImportError:
        print("Error: openpyxl is not installed. Please install it with 'pip install openpyxl'")
        # 尝试安装openpyxl
        try:
            import subprocess
            subprocess.run([sys.executable, '-m', 'pip', 'install', 'openpyxl'], check=True)
            # 重新尝试保存
            df = pd.DataFrame(data)
            summary_df = pd.DataFrame(summary_data)
            with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
                if not df.empty:
                    df.to_excel(writer, sheet_name='Detailed Results', index=False)
                if not summary_df.empty:
                    summary_df.to_excel(writer, sheet_name='Summary', index=False)
            print(f"Results saved to XLSX: {xlsx_path}")
        except Exception as e:
            print(f"Error installing openpyxl or saving Excel file: {e}")
    except Exception as e:
        print(f"Error saving Excel file: {e}")


def main():
    # 直接使用配置文件中的设置
    config = SimulationConfig()
    
    print(f"\n====================================")
    print(f"Running experiment with:")
    print(f"Strategy: {config.AGENT_STRATEGY}")
    print(f"Number of robots: {config.NUM_ROBOTS}")
    print(f"Room complexity: {config.ROOM_COMPLEXITY}")
    print(f"Dirt distribution: {config.DIRT_DISTRIBUTION}")
    print(f"Max steps: {config.MAX_STEPS}")
    print(f"Number of experiment runs: {config.NUM_EXPERIMENT_RUNS}")
    print(f"====================================")
    
    # 运行实验
    results = run_batch_experiments(config)
    
    # 打印摘要
    print(f"\n=== Summary ===")
    print_summary(results)
    
    # 保存结果
    save_results_to_files(results, config)


if __name__ == "__main__":
    main()