# draw_robot — 绘画机器人路径优化

UltraArm P340 + 激光头 绘画机器人的路径与笔画生成优化研究项目。完整方案见 [swirling-petting-crayon.md](swirling-petting-crayon.md)；线上真实 pipeline 描述见 [项目说明.md](项目说明.md)；并行的 TeleStyle 蒸馏方案见 [2026-06-11-telestyle-distillation-design.md](2026-06-11-telestyle-distillation-design.md)。

---

## ⚠️ 2026-06-15 代码现状说明（覆盖 6-12，必读）

读了 [Painting-Robot/](Painting-Robot/) 真实代码后，发现**双 motion pipeline**：
- **A. 激光路径**：[utils/laser_action/sketchnc.py](Painting-Robot/my-art-style-app/utils/laser_action/sketchnc.py) + [lasermove.py](Painting-Robot/my-art-style-app/utils/laser_action/lasermove.py)（横向光栅扫描 + M3/M5/M21 + 手写 NC parser + 轮询到位）
- **B. 黑笔路径**：[utils/pen_action/pen_gcode.py](Painting-Robot/my-art-style-app/utils/pen_action/pen_gcode.py)（skeleton/contour 提取 + chaikin 平滑 + merge_nearby + Z 抬落笔 + 变 F + pymycobot 原生 play_gcode_file）

且：F 是 0-100 百分比速度（非物理单位），mergeagent/painting.py 是新现代 agent，call_draw 实际有 3 个 mode（含 face）。详细修正记录在 [swirling-petting-crayon.md](swirling-petting-crayon.md) 顶部"🔧🔧 2026-06-15"块。

### 现有代码当前状态

| 模块 | 状态 | 说明 |
|---|---|---|
| `common/motion_model.py` | ✅ 主线 | 梯形耗时模型；F→mm/s 由标定建立 |
| `common/stroke.py` | ✅ 主线 | 通用 Stroke 数据结构 |
| `robot/ultraarm_iface.py` | ✅ 主线 | Mock + 真机接口；需加 `set_laser_power(pwm)` |
| `robot/laser_gcode_writer.py` | ✅ 主线 | 激光 dialect：G0/G1 + M3/M5 + M21 PWM |
| `robot/pen_gcode_writer.py` | ✅ 主线 | pen dialect：G0/G1 + Z lift/drop + 变 F + dwell |
| `robot/gcode_writer.py` | ❌ DEPRECATED | 错误的 pen-as-M3/M5；只留作 vtracer PoC 实验，不能上真机 |
| `calibration/measure_motion.py` | ⚠️ 需扩展 | F→mm/s 映射；laser_cmd_delay；Z 抬落笔时长 |
| `tools/visualize.py` | ✅ 主线 | matplotlib 对比图 |
| `baseline/sketchnc_wrapper.py` | ✅ 主线 | thin-wrap 真实 sketchnc + path_planner_fast，4 档对比 |
| `baseline/pen_gcode_wrapper.py` | ✅ 主线 | thin-wrap 真实 pen_gcode，centerline/contour 两档 |
| `eval/batch_benchmark.py` | ⚠️ 待改造 | 改为同时对比 laser + pen wrapper |
| `pipeline/png_to_svg.py`（vtracer 封装）| 🔁 备选 | 当前两条 pipeline 都不用 vtracer；保留作实验 |
| `baseline/svg_to_strokes.py` | 🔁 备选 | 同上 |
| `baseline/tsp_solver.py` | 🔁 备选 | 与 `path_planner_fast.py` 功能重叠 |
| `baseline/lkh_reorder.py` | 🔁 备选 | 同上 |
| `pipeline/run_pipeline.py` | 🔁 备选 | 串接 vtracer 路径 |

### 待新建（Phase 0 / 1）

| 模块 | 阶段 | 用途 |
|---|---|---|
| Calibration 扩展（F→mm/s 表 + 激光延迟）| Phase 0 | 真机上跑一次，写入 `motion_params.json` |
| `tools/patch_pen_local2opt.py` | Phase 1 | 把 pen_gcode 的 greedy 排序换成 path_planner_fast.local2opt（免费的工程优化）|

---

## 安装

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

可选 deps：`elkai`（LKH-3 Python 绑定）；不装则默认走 OR-Tools。

## 本地干跑

```bash
# 1. mock 模式跑标定
python -m calibration.measure_motion --mock --output motion_params.json --report mock_report.json

# 2. 单元测试
pytest tests/ -v
```

主线 baseline (`baseline/sketchnc_wrapper.py`) 待建后，正确的对比命令应该是它而不是 `lkh_reorder.py`。

## 备选矢量化实验（vtracer 路径，非主线）

仅作算法对照，当前不进真机：

```bash
python -m baseline.lkh_reorder --svg data/sample_fragmented.svg \
    --motion-params motion_params.json --output outputs/fragmented.gcode

python -m tools.visualize --svg data/sample_fragmented.svg \
    --motion-params motion_params.json --output outputs/fragmented.compare.png
```

## 真机模式

```bash
pip install pymycobot
python -m calibration.measure_motion --port /dev/ttyUSB0 --output motion_params.json
```

注意：当前 `RealUltraArm` 没有激光功率控制，标定真机前需先实现 `set_laser_power(pwm)`。

## 目录结构

- `common/` — 共享：motion model、stroke 数据结构
- `robot/` — 机械臂接口（Real + Mock）、gcode 生成（pen 版待替换为激光版）
- `calibration/` — 运动参数标定
- `baseline/` — 主线待建 `sketchnc_wrapper`；其他文件为备选矢量化实验
- `pipeline/` — vtracer 串接（备选实验）
- `tools/` — 可视化
- `eval/` — 批量 benchmark
- `tests/` — 单元测试
- `data/` — 样例 SVG（仅备选矢量化路径用）
- `outputs/` — 生成的 gcode、报告、对比图（gitignore）
- `TeleStyle/` — 线上图生图模型（Qwen-Image-Edit + 2 个 LoRA）的本地 inference 代码
- `informative-drawings/` — **已废弃**：最初误认为是线上风格化模型，实际用 TeleStyle。保留不动以免破坏 git 历史。

## 与并行 ML 工作的关系

- **TeleStyle 蒸馏工作流**（[2026-06-11-telestyle-distillation-design.md](2026-06-11-telestyle-distillation-design.md)）：图像生成阶段 30s→2s。优先级高，先做。
- **本仓 Phase 1 工程改进**：把 pen_gcode 的 greedy 排序替换为 path_planner_fast.local2opt（无 ML，可立刻 ship）。
- **本仓 Phase 2 神经笔画生成器**（[swirling-petting-crayon.md](swirling-petting-crayon.md)）：端到端联合优化几何+排序、可控笔画数、语义优先级学习。pen_gcode 已经做了 skeleton+merge+smooth+变 F，所以 Phase 2 的价值主张已重新定位（详见 plan §Phase 2）。

三个工作流互补，互不冲突。

## 上游 Painting-Robot 真实代码位置

需要做对比/调用 baseline 时，参考：

- 激光路径核心：[Painting-Robot/.../laser_action/sketchnc.py](Painting-Robot/my-art-style-app/utils/laser_action/sketchnc.py) · [lasermove.py](Painting-Robot/my-art-style-app/utils/laser_action/lasermove.py)
- 笔路径核心：[Painting-Robot/.../pen_action/pen_gcode.py](Painting-Robot/my-art-style-app/utils/pen_action/pen_gcode.py)（1693 行，最完整的模块）
- 共享路径优化器：[Painting-Robot/.../utils/path_planner_fast.py](Painting-Robot/my-art-style-app/utils/path_planner_fast.py)
- 现代 agent 入口：[Painting-Robot/.../mergeagent/painting.py](Painting-Robot/my-art-style-app/mergeagent/painting.py)（2680 行 Flask app，Pi 4 + LCD）
- 旧 CLI 入口：[Painting-Robot/.../utils/ldraw.py](Painting-Robot/my-art-style-app/utils/ldraw.py)（走 sketchnc 激光路径）
- 后端：[Painting-Robot/Gn-image/merge/merged_backend.py](Painting-Robot/Gn-image/merge/merged_backend.py)（FastAPI + RabbitMQ + 两条 worker 队列）
