# Multi-Robot Cleaning Simulation System

## 多机器人清洁模拟系统

### Introduction / 项目简介

This project is a multi-robot cleaning simulation system designed to research and compare the performance of different robot collaboration strategies in cleaning tasks. The system simulates multiple robots navigating in an environment, avoiding obstacles, collecting dust, and managing battery levels.

本项目是一个多机器人清洁模拟系统，旨在研究和比较不同机器人协作策略在清洁任务中的表现。系统模拟多个机器人在环境中导航、避障、收集灰尘和管理电池电量。

### Features / 功能特性

- **Multiple Strategies** / **多种策略**: Supports multiple robot control strategies including baseline, zone-based, shared-map, and pheromone-based approaches
- **Environment Simulation** / **环境模拟**: Simulates different room complexities (simple/complex) and dirt distributions (uniform/clustered)
- **Battery Management** / **电池管理**: Implements realistic battery consumption and charging mechanics
- **Collision Avoidance** / **避障功能**: Robots can detect and avoid obstacles and other robots
- **Data Collection** / **数据收集**: Automatically collects key metrics including dirt collected, coverage, charging events, etc.
- **Result Export** / **结果导出**: Exports results to CSV and Excel files for analysis
- **Visualization** / **可视化**: Provides real-time visualization of the simulation

### Installation / 安装说明

1. **Clone the repository** / **克隆仓库**:
```bash
git clone <repository-url>
cd multi_robot_cleaning
```

2. **Create a virtual environment** / **创建虚拟环境**:
```bash
python -m venv .venv
```

3. **Activate the virtual environment** / **激活虚拟环境**:
- Windows:
```bash
.venv\Scripts\activate
```
- Linux/Mac:
```bash
source .venv/bin/activate
```

4. **Install dependencies** / **安装依赖**:
```bash
pip install -r requirements.txt
```

### Usage / 使用方法

#### Running a Single Experiment / 运行单个实验

Modify the configuration in `src/config.py` and run:

修改 `src/config.py` 中的配置，然后运行：

```bash
python src/experiments/run_experiment.py
```

#### Running Main Experiment / 运行主实验

Run the main experiment with pre-defined configurations:

运行预定义配置的主实验：

```bash
python src/experiments/run_main_experiment.py
```

This will test 4 strategies (baseline, zone_based, shared_map, pheromone_based) with 3 robot counts (2, 4, 8) under complex room conditions with uniform dirt distribution.

这将测试4种策略（baseline、zone_based、shared_map、pheromone_based）在3种机器人数量（2、4、8）下，在复杂房间环境和均匀灰尘分布条件下的表现。

#### Running Extension Experiment / 运行扩展实验

Run the extension experiment to test strategy robustness across different environments:

运行扩展实验以测试策略在不同环境下的稳健性：

```bash
python src/experiments/run_extension_experiment.py
```

This will test 4 strategies with 8 robots across 4 environmental conditions:
- simple + uniform
- simple + clustered
- complex + uniform
- complex + clustered

这将测试4种策略在8个机器人配置下，在4种环境条件下的表现：
- simple + uniform（简单房间 + 均匀分布）
- simple + clustered（简单房间 + 聚集分布）
- complex + uniform（复杂房间 + 均匀分布）
- complex + clustered（复杂房间 + 聚集分布）

### Project Structure / 项目结构

```
multi_robot_cleaning/
├── src/
│   ├── config.py          # Simulation configuration / 模拟配置
│   ├── simulation.py      # Core simulation logic / 模拟核心逻辑
│   ├── environment.py     # Environment implementation / 环境实现
│   ├── visualize.py       # Visualization module / 可视化模块
│   ├── metrics.py         # Metrics collection / 指标收集
│   ├── main.py            # Main entry point / 主入口
│   └── strategies/        # Robot strategies / 机器人策略
│       ├── baseline_agent.py
│       ├── zone_based_agent.py
│       ├── shared_map_agent.py
│       └── pheromone_based_agent.py
├── src/experiments/       # Experiment scripts / 实验脚本
│   ├── run_experiment.py
│   ├── run_main_experiment.py
│   └── run_extension_experiment.py
├── results/               # Output results / 输出结果
├── requirements.txt       # Dependencies / 依赖列表
└── README.md              # This file / 本文件
```

### Configuration / 配置说明

Key configuration parameters in `src/config.py`:

`src/config.py` 中的关键配置参数：

| Parameter / 参数 | Description / 描述 | Default / 默认值 |
|------------------|-------------------|------------------|
| `AGENT_STRATEGY` | Robot control strategy / 机器人控制策略 | "baseline" |
| `NUM_ROBOTS` | Number of robots / 机器人数量 | 2 |
| `ROOM_COMPLEXITY` | Room complexity: "simple" or "complex" / 房间复杂度 | "complex" |
| `DIRT_DISTRIBUTION` | Dirt distribution: "uniform" or "clustered" / 灰尘分布 | "uniform" |
| `MAX_STEPS` | Maximum simulation steps / 最大模拟步数 | 5000 |
| `NUM_EXPERIMENT_RUNS` | Number of experiment runs / 实验运行次数 | 10 |
| `RANDOM_SEED` | Random seed for reproducibility / 随机种子 | 42 |

### Output Files / 输出文件

The system generates the following output files in the `results/` directory:

系统在 `results/` 目录中生成以下输出文件：

1. **Strategy-specific files** / **策略特定文件**:
   - `<strategy>-<num_robots>-<room_complexity>-<dirt_distribution>.csv`
   - `<strategy>-<num_robots>-<room_complexity>-<dirt_distribution>.xlsx`

2. **Summary files** / **汇总文件**:
   - `all-results-<room_complexity>-<dirt_distribution>.csv/xlsx` (main experiment / 主实验)
   - `all-results-extension.csv/xlsx` (extension experiment / 扩展实验)

Each file contains:
- **Detailed Results** sheet: Raw data from each experiment run
- **Summary** sheet: Aggregated statistics (average values)

每个文件包含：
- **Detailed Results**（详细结果）工作表：每次实验运行的原始数据
- **Summary**（汇总）工作表：聚合统计数据（平均值）

### Metrics / 指标说明

| Metric / 指标 | Description / 描述 |
|--------------|-------------------|
| `dirt_collected` | Number of dirt particles collected / 收集的灰尘数量 |
| `remaining_dirt` | Number of dirt particles remaining / 剩余灰尘数量 |
| `charging_events` | Number of charging events / 充电事件数量 |
| `depleted_robots` | Number of robots that ran out of battery / 耗尽电量的机器人数量 |
| `coverage` | Percentage of explored area / 探索覆盖率 |
| `steps` | Number of simulation steps / 模拟步数 |
| `success` | Whether the task completed successfully / 任务是否成功完成 |
| `termination_reason` | Reason for simulation termination / 模拟终止原因 |

### License / 许可证

This project is for research purposes. Please contact the author for usage permissions.

本项目仅供研究使用。使用权限请联系作者。

### Contact / 联系方式

For questions or issues, please contact the project maintainer.

如有问题或疑问，请联系项目维护者。