# 绘画机器人路径优化 — 端到端神经笔画生成器

---

## 🔧🔧 2026-06-15 第二轮重大修正（必读，覆盖 6-12 修正）

读 [Painting-Robot/](Painting-Robot/) 真实代码后发现，[项目说明.md](项目说明.md) 自己也漏了 **7 个关键事实**。这些事实改变了 Phase 0 baseline 设计与 Phase 2 ML 方案的价值主张。本节是新增的、最新的修正记录；6-12 那一轮也已就地更新，但本节优先级最高。

| # | 我之前（基于 项目说明）的认知 | 真实情况（基于 Painting-Robot 源码） |
|---|---|---|
| 1 | 一条 motion pipeline：sketchnc 横向扫描 + path_planner_fast 排序 | **两条并行 motion pipeline**：（A）激光路径 [utils/laser_action/sketchnc.py](Painting-Robot/my-art-style-app/utils/laser_action/sketchnc.py) + [lasermove.py](Painting-Robot/my-art-style-app/utils/laser_action/lasermove.py)；（B）黑笔路径 [utils/pen_action/pen_gcode.py](Painting-Robot/my-art-style-app/utils/pen_action/pen_gcode.py)（1693 行的高度工程化模块） |
| 2 | NC 默认 `feed_rate=18.0` 是 mm/s 或 mm/min 未知 | **既不是 mm/s 也不是 mm/min**——`lasermove.clamp_speed` 把 F 限制到 [1,100] 后直接传给 `ultraArmP340.set_coords(coords, speed)`，是 **0-100 百分比速度**。具体 mm/s 由 pymycobot 固件内部映射，需要标定。**之前 plan 里"F18 单位不明"的 TBD 已解决——是百分比** |
| 3 | pen 模式只是历史遗留 | **pen 模式是完整、最新的另一条路**：skeleton 化 + chaikin/RDP 平滑 + merge_nearby_strokes（按 gap+角度合并） + 按曲率/笔粗变 F + Z 抬落笔（lift_z=-23, drop_z=-31, 8mm 行程） + pen_down_dwell_s=0.12s。**已经实现了我 Phase 2 想做的 ~80%**（少 ML 端到端 + 全局排序），仅排序用最简贪心未上 local2opt |
| 4 | 主入口是 [agent_go_gui.py](Painting-Robot/my-art-style-app/agent_go_gui.py) 调用 ldraw.py | **新的"现代"入口是 [mergeagent/painting.py](Painting-Robot/my-art-style-app/mergeagent/painting.py)**（2680 行 Flask app，含 RaspberryPi LCD/touch/QR/WiFi UI），动态加载 pen_gcode，调 `generate_pen_nc_from_image` 走 pen 模式。ldraw.py 是旧 CLI |
| 5 | call_draw 支持 2 个 mode：common 和 svg | **支持 3 个 mode**：common、svg、**face**（脸生图）；painting.py 还认 `voice_text2img`。当前 call_draw_new 不论 mode 都发 `text2img` |
| 6 | NC 用 M3/M5/M21 控制激光开关与功率 | **只有激光模式用 M3/M5/M21**；**pen 模式完全不用 M3/M5/M21**，只用 `G1 Z{drop_z}` 落笔、`G1 Z{lift_z}` 抬笔，且 lasermove.py 是手写 NC parser 但 pen 模式用 pymycobot 自带的 `arm.play_gcode_file(nc_path)` |
| 7 | 工作区 72 × 78 mm | **三种工作区并存**：sketchnc 默认 72×78、pen_gcode 默认 72×70、painting.py pen 配置 **140×70 mm**（x ∈ [-70, 70]）。机械臂同时有激光头和笔架两种末端，按场景换装 |
| 8 | 激光开关延迟未知 | **`laser_cmd_delay=0.03s`**（实测过的常数），`force_laser_off` 重试 3×0.05s。Pen 模式无此项 |
| 9 | 反馈/到位检测细节未知 | **激光模式逐条 G0/G1 都要轮询位置确认到位**：`reach_tol=0.5mm, reach_timeout=20s, poll_interval=0.05s`。pen 模式不做此事（pymycobot 内部处理）。**polling 是激光模式的隐藏开销源**：上百条短扫描线，单 polling 就 ≥几秒 |

### 直接影响（写入下方各节）

- **Phase 0 baseline 必须 double**：除已写好的 [baseline/sketchnc_wrapper.py](baseline/sketchnc_wrapper.py)（laser）外，需新写 [baseline/pen_gcode_wrapper.py](baseline/pen_gcode_wrapper.py)（pen）。同一张 PNG 在两条 pipeline 上都跑、出对比数。
- **Phase 2 ML 价值主张重新定位**：pen_gcode 已经做了 skeletonization + merge + smooth + 变 F，所以"用 ML 替代 raster 扫描"的 framing **对 laser 仍然成立、对 pen 已是同维度竞争**。Phase 2 的真正新增价值是：(a) 端到端联合优化几何与排序（pen_gcode 的 greedy 排序留空间）；(b) **抽象/笔画数控制**（CLIPasso 风格的 N-stroke 限定，pen_gcode 的 skeletonization 无法在保证语义的前提下显著降笔画数）；(c) 学习"人类绘画顺序优先级"（先轮廓再细节、强调五官等），而 skeletonization 不懂语义。
- **时间模型简化**：F 是百分比 → motion_params.json 里存 `(F, 实测 mm/s)` 几个采样点+线性插值即可，不必再纠结单位。
- **支持双 NC dialect**：laser NC（M3/M5/M21/G0/G1）与 pen NC（G0/G1 含 Z）。Phase 2 神经笔画生成器的下游 emitter 应可配置 dialect。
- **Phase 2 训练数据来源更广**：除 text2img、img2img 外，还应包含 face 模式与 voice_text2img 的真实业务输入。

### 关于 mergeagent/painting.py 的潜在 scope creep 警告

`painting.py` 内嵌了 LCD/触屏/WiFi/QR/进度估算/语音模式切换/状态机等大量 UI 与产品逻辑。本方案不动这些，只关心：(a) `generate_pen_nc_from_image` 的参数；(b) `load_pen_gcode_api` 的动态加载机制。要替换 pen 模式 NC 生成器，最干净的做法是替换它返回的 `module_path`，而不是改 painting.py 自身。

---

## 🔧 2026-06-12 修正记录

收到 [项目说明.md](项目说明.md) 后第一轮修正（已被 6-15 修正覆盖一部分，保留作历史）。

| # | 原方案假设（错误）| 实际情况 |
|---|---|---|
| 1 | 风格迁移用 informative-drawings | **TeleStyle = Qwen-Image-Edit-2509 + telestyle LoRA + Lightning 4-step LoRA**，4 步推理热启动 ~30–36 s |
| 2 | 线性 pipeline：T2I → 线稿 → SVG → gcode | **两条并行模式**：text2img（Infinity）OR img2img（TeleStyle），互斥；agent 当前只用 text2img |
| 3 | vtracer 把 PNG 转 SVG | **vtracer 不在当前 pipeline 里**。实际是 `sketchnc.py` 做**水平光栅扫描线**提取（0.2mm 行距），输出激光"扫描填充"路径而非矢量笔画 |
| 4 | 笔上下（pen on paper）| **激光头**：M3/M5 控激光开关、M21 P{0–255} 控功率（默认 253），feed_rate=18 |
| 5 | 需要新建 TSP 求解器 | **`path_planner_fast.py` 已存在**：默认 KDTree+local 2-opt（`local2opt`），可选 OR-Tools 全局 TSP。我们做的应该是**封装 + 对比 + 替代**，不是从头实现 |
| 6 | 没考虑并行的 ML 工作 | **TeleStyle 蒸馏设计已开工**（[2026-06-11-telestyle-distillation-design.md](2026-06-11-telestyle-distillation-design.md)）：把 TeleStyle 30s→1-2s，目标 LiteSketcher 0.6B + 1-step。我们的方案应**与之互补、排在它之后**。|

**对 Phase 1 / 2 的影响**：

- ✅ **Phase 2（神经笔画生成器）方向反而更对了**：现有 `sketchnc.py` 输出的是横向扫描线（激光填充式），项目说明 §13 自己也指出"动作目标偏扫描线而非语义笔画"。我们的方案是替换为人类可读的笔画，**收益不只是时间，还包括绘画质量**。
- ⚠️ **Phase 1 大部分代码方向需要调整**：原 `pipeline/png_to_svg.py`、`baseline/svg_to_strokes.py`、`baseline/tsp_solver.py`、`baseline/lkh_reorder.py` 都基于"vtracer 矢量化 + 自建 TSP"的错误前提。这些代码**不是 throw away**——保留为"备选矢量化路径实验"——但当前主线 baseline 应该是**封装 `sketchnc.py + path_planner_fast.py`** 做真实对比。
- ⚠️ **gcode_writer.py 需重写**：从 pen up/down 改为激光 M3/M5 + M21 PWM。
- ✅ **calibration、motion_model、stroke、visualize 等通用模块保留**。

**与 TeleStyle 蒸馏的关系**：两个 ML 工作流互不冲突——

- 蒸馏：图像生成阶段 30s→2s（解决交互延迟）→ **当前更紧急，优先做**
- 我们的 Phase 2：扫描线→人类笔画（解决绘画质量 + 进一步减少机械臂耗时）→ **蒸馏落地后接力**

---

## Context（背景与目标，已纠正）

**现有方案（修正版）**：

```
用户语音/文本 ─► ASR ─► LLM agent (call_draw)
                         │
                         ▼
              ┌──────────┴──────────┐
              │                     │
   (mode=text2img)            (mode=img2img)
              │                     │
   Infinity ──► PNG       Qwen-Image-Edit+TeleStyle LoRA ──► PNG
              │                     │
              └──────────┬──────────┘
                         ▼
              sketchnc.py（二值化 + 水平扫描线提取）
                         │
                         ▼
              path_planner_fast.py（KDTree + local 2-opt）
                         │
                         ▼
              NC/G-code（G0/G1 + M3/M5 + M21 激光功率）
                         │
                         ▼
              ultraArmP340 + 激光头  (工作区 72×78 mm)
```

注意：agent 当前 (`call_draw_new.py`) 不论 `mode` 参数都发 `mode=text2img`，img2img 路径在 agent 里事实上是死代码。

**瓶颈定位（修正版）**：

- **text2img 模式**：Infinity ~秒级 + sketchnc/path_planner ~秒级 + 激光绘制（视图像复杂度，碎屑多时空移浪费严重）
- **img2img 模式**：TeleStyle **30+ 秒**（最大瓶颈，正在通过蒸馏解决）+ 后续同 text2img
- **绘制阶段共有问题**：`sketchnc.py` 走的是激光填充式横向扫描线，每行都要 laser on/off，**生成的不是人类笔画**，且空移虽经 local2opt 优化但几何本身就不友好（很多平行短段）

**优化思路**：训练一个**摊销（amortized）的前馈神经笔画生成器**，同时优化"画什么 + 怎么排序 + 走哪条方向"，让模型在视觉相似度损失之外承担一个由 UltraArm P340 + 激光真实运动模型推导的可微"绘制耗时损失"。**替换的是 `sketchnc.py + path_planner_fast.py`**，不是我之前以为的"vtracer + 自建 TSP"。

**⚠️ 与 CLIPasso 的本质区别（关键澄清）**：
- **CLIPasso 是 per-image optimization**：对每张新图都要跑 ~2000 步梯度下降通过 DiffVG，单张 ~6 分钟。这个范式如果直接套用，反而会让整个系统更慢，与我们的目标背道而驰。
- **我们要做的是 amortized feedforward model**：训练阶段一次性在大数据集上把"如何把图像变笔画序列"的能力压进网络权重；推理阶段就是一次普通前向（autoregressive 256 步 × 10ms ≈ **2.5 秒**），不做任何在线优化。
- **CLIPasso 在本方案中只出现在两处**：(1) 借用它的训练目标形式（DiffVG 渲染 + 视觉相似度损失，但只在我们训练自己的网络时用）；(2) 用 CLIPasso 离线生成一批 `(image, stroke_set)` teacher 数据，给我们的解码器做暖启（见后文"CLIPasso 教师启动"）。
- **类比**：CLIPasso 之于本方案 ≈ 经典 NeRF（per-scene optimization）之于 Instant-NGP / generalizable NeRF（feedforward）。我们做的是"generalizable" 版本。

让笔画顺序作为输出的一部分被联合优化是本方案的核心创新——不是抄 CLIPasso。

**为什么端到端优于"先生成再排序"**：纯粹的 TSP 重排只能在固定的笔画集合上找最短遍历；联合优化允许模型把一条笔画的端点挪 5mm，从而消除一段 50mm 的抬笔空走。几何与顺序的耦合是这一方案的核心收益来源。

**为什么 ML（这里用可微优化 + 可选 RL fallback）优于纯经典方法**：经典 LKH/OR-Tools 是 Phase 1 的必备 baseline，但只能优化排序、动不了几何；当 Phase 1 已经达到瓶颈后，进一步加速必须改造几何，这只能通过可微/可学习的方法做到。

---

## 推荐方案

### 总体结构（6-15 修正版）

```
   [text2img]                [img2img]                 [face]
   Infinity (保留)   Qwen+TeleStyle LoRA (保留)   人脸编辑（保留）
        │                       │                       │
        │                       │ (蒸馏 30s→2s          │
        │                       │  独立工作流)           │
        └───────────┬───────────┴───────────────────────┘
                    ▼  RGB PNG
        ┌───────────────────────────────────────┐
        │   神经笔画生成器（本方案 Phase 2）     │
        │   PNG → ordered strokes (with power   │ ◄── 联合损失：
        │   or Z lift/drop + variable feed)     │     视觉 (LPIPS+L1)
        └────┬─────────────────────────────┬────┘     + 可微耗时
             │                             │
             ▼ (dialect=laser)             ▼ (dialect=pen)
   M3/M5/M21 NC                  G0/G1 + Z lift/drop NC
   (替换 sketchnc.py +            (替换 pen_gcode.py 的
    path_planner_fast)             skeleton+merge+smooth+
                                   greedy 排序部分)
             │                             │
             ▼                             ▼
   ultraArmP340 + 激光头           ultraArmP340 + 笔架
   (lasermove.py 解析,             (pymycobot play_gcode_file,
    含 0.5mm/50ms 到位轮询)         无显式轮询)
```

**两条路并存的现实**：用户根据末端（激光头 / 笔架）切换。Phase 2 模型本身可以共享，下游 NC emitter 区分 dialect。

**保留**：Infinity、TeleStyle（蒸馏由独立工作流处理）、mergeagent/painting.py 的所有 UI/产品逻辑。

**替换**：
- 在 **laser** 路径上替换 `sketchnc.py + path_planner_fast.py`
- 在 **pen** 路径上替换 `pen_gcode.py` 中的 skeleton/contour 提取 + greedy 排序部分（保留其 Z 抬落笔逻辑、变 F 逻辑、参数集）

**输入兼容**：模型接受任意 RGB PNG（Infinity 彩色卡通、TeleStyle 彩色线稿、face 模式人脸编辑结果），不假设是纯黑白线稿。

### 模型架构

- **图像编码器**：从头训练的 ConvNeXt-T（CLIP ViT 对线稿过强）。
- **自回归 Bezier 解码器**：6 层 Transformer decoder，d_model=256，每步输出一条笔画：
  - 4 个 cubic Bezier 控制点（normalized [0,1]²，8 维）
  - 1 个方向 logit（见下）
  - 1 个 `[STOP]` logit
  - **1 个激光功率 logit**（normalized [0,1]，映射到 M21 P{0–255}）—— 当前 `sketchnc.py` 固定 power=253；本方案允许模型按笔画**调整功率**做明暗变化（替代灰度阴影），这是 vector-only pipeline 无法做到的
- **可微栅格化**：DiffVG（[github.com/BachiLi/diffvg](https://github.com/BachiLi/diffvg)，论文 [tzumao/diffvg](https://people.csail.mit.edu/tzumao/diffvg/)），笔画 alpha 用 power 调制
- **方向选择**：每条笔画一个 Gumbel-softmax 方向标量，控制 P0→P3 还是 P3→P0；训练时 soft（τ 从 1.0 退火到 0.1），推理时 hard 阈值 0.5。Bezier 反向是免费的（控制点倒序）。

**为什么用自回归而非 set-output + 独立 orderer**：set-output 的排列不变性与"相邻笔画端点距离"目标冲突；自回归解码在生成第 i+1 条笔画时可以看到第 i 条的真实端点，让几何能因排序而调整。Paint Transformer（[arxiv 2108.03798](https://arxiv.org/abs/2108.03798)）是相关先例。

### 损失函数

`L_total = L_LPIPS + 0.5·L_L1 + λ(t)·L_time + 0.01·L_count`

- **L_visual**（L_LPIPS + L_L1）：DiffVG 把笔画渲染到白底画布，与 Informative Drawing 输出对比。
- **L_time**：**可微梯形速度模型 + 激光开关延迟**（关键创新点）
  - 单笔绘制时间：`arc_length(Bezier) / v_draw`（即 gcode F18，**单位需在标定阶段确认是 mm/s 还是 mm/min**），弧长用 16-point Gauss-Legendre 积分（可微，快）
  - 笔间空移时间（梯形 profile，距离 d，G0 最大速度 v_max，加速度 a）：
    - 距离够长（达到 cruise）：`t = d/v_max + v_max/a`
    - 短距离（三角 profile）：`t = 2·sqrt(d/a)`
    - 两支用 `torch.where`，piecewise 可微
  - **激光开关延迟**：每次 M3/M5 切换加常量 `t_laser_toggle`（实测，约 50–200 ms 量级，由 ultraArmP340 PWM 响应决定，远小于原来设想的 pen toggle 0.3 s）
  - **必须先做机器人 + 激光标定**：测 20 段不同距离的移动 + 测 M3/M5 切换的最小可识别延迟，最小二乘拟合 `(v_draw, v_travel, a, t_laser_toggle)`。预估 `v_travel≈80 mm/s, a≈200 mm/s²`，但务必实测，特别是 `v_draw` 因为 sketchnc 默认 F18 的单位不明。
- **L_count**：平均笔画数，弱正则。
- **λ 退火**：epoch 0–10 用 λ=0 训纯视觉质量；epoch 10–40 线性升到 λ_target（让 L_time 梯度量级与 L_LPIPS 相当）；epoch 40–60 fine-tune。**不能上来就高 λ，否则模型会塌成"画一条线就 STOP"**。
- **方向 logit 的梯度只来自 L_time**（视觉损失对方向无感），所以方向学习完全由 λ 驱动；要单独记录"方向翻转率 vs epoch"来确认它在学。

### 训练数据（修正版）

参考 TeleStyle 蒸馏设计文档（[2026-06-11-telestyle-distillation-design.md](2026-06-11-telestyle-distillation-design.md) §4.1）的数据来源策略：

| 来源 | 数量 | 用途 |
|---|---|---|
| Infinity 历史输出（`/data/hyj/result/text2img*`）| 5,000 | text2img 路径的真实输入分布 |
| TeleStyle 历史输出（`/data/hyj/result/img2img*`，或蒸馏后 LiteSketcher 输出）| 4,000 | img2img 路径的真实输入分布 |
| COCO + OpenImages 自然图 → 现有 sketchnc 跑出粗 stroke set | 3,000 | 增加几何多样性，泛化 |
| Quick-Draw（~5M 草图）| — | 仅做笔画结构先验的早期预训 |

**与蒸馏工作的协同**：蒸馏产出的 LiteSketcher 输出可直接喂给本方案作训练输入，避免重复 30s 推理；如蒸馏未就绪，先用现有 TeleStyle 慢速产出 4k 张离线缓存。

训练分辨率 256×256，推理可上 512×512。

### 关键稳定性技巧：CLIPasso 教师启动（仅训练时使用，不影响推理速度）

冷启动时 decoder 不知道笔画长什么样，autoregressive 联合训练极易发散。Bootstrap 流程：

1. **离线一次性**：用现成 CLIPasso（[arxiv 2202.05822](https://arxiv.org/abs/2202.05822)，[github.com/yael-vinker/CLIPasso](https://github.com/yael-vinker/CLIPasso)）跑 5k 张图，每张 ~6 分钟，约 3 天单卡跑完，得到 `(image, stroke_set)` 对。**这是一次性预处理，不进入在线推理路径**。
2. 把笔画集按 nearest-neighbor 规范排序后，对 decoder 做 5 epoch 的 teacher-forcing 预训练。
3. 再进入 §损失函数 中的 λ 退火联合训练。

> 再次强调：上线后用户每次说一句话生成一张图，**不会再调用 CLIPasso**——只走我们训好的解码器，一次前向 ~2.5s。

### Fallback：两阶段方案（如果 Phase 2 第 6 周联合训练仍不稳定）

- **Stage A**：直接复用 CLIPasso 生成笔画集合（set output，无顺序、无方向）。
- **Stage B**：用 **POMO**（[arxiv 2010.16011](https://arxiv.org/abs/2010.16011)，比 Kool 的 Attention Model [arxiv 1803.08475](https://arxiv.org/abs/1803.08475) 更稳）训一个 learned orderer：
  - 输入 `(N, 4)` 张量（每条笔画两端点 P0、P3）
  - 输出排列 + 每条笔画方向
  - REINFORCE，reward = −T_time
  - 单卡 1–2 天可训完，N≤256 完全够用
- **不选 DIFUSCO**（[arxiv 2302.08224](https://arxiv.org/abs/2302.08224)）作为 fallback：扩散更重、推理更慢，在 N≤256 的小规模问题上 POMO 足矣。DIFUSCO 适合 N≥1000 的工业级 TSP。

代价：失去几何-顺序联合优化（凭直觉约 10–15% 的速度收益没了），但排序-only 的收益依然显著。

---

## 实施分阶段路线图（修正版，共 8 周）

**前置条件**：TeleStyle 蒸馏工作（独立工作流）应优先推进。本方案 Phase 1 可与蒸馏并行；Phase 2 训练对 GPU 占用大，建议在蒸馏完成、Lite服务上线后再启动。

### Phase 0（第 1 周）— 修正后的 Baseline，必须先做
**6-15 修正：要做的是双 baseline，不是单 baseline。**

1. **机器人标定**：扩展 `calibration/measure_motion.py`：
   - 在 ultraArmP340 上测多个 F 值（如 F=10, 20, 30, 50, 80）对应的实际 mm/s——**因为 F 是 0-100 百分比，不是物理单位**（lasermove.clamp_speed 确认）
   - 测 G0 加速段（不同距离的实际耗时拟合 `a`）
   - 测 `laser_cmd_delay=0.03s` 实际值（应已固定，但验证）
   - 测 pen 模式的 Z 抬落笔耗时（8mm 距离 × travel_feed → 实际秒数）+ pen_down_dwell_s=0.12s
   - 测 lasermove.py 的 `poll_interval=0.05s` 在多短的 G1 段会成为瓶颈
   - 输出 `motion_params.json`：含两个 dialect 的常量
2. **双 baseline 封装**：
   - **A. Laser baseline**：[baseline/sketchnc_wrapper.py](baseline/sketchnc_wrapper.py)（**已写**），thin-wrap [Painting-Robot/.../sketchnc.py](Painting-Robot/my-art-style-app/utils/laser_action/sketchnc.py) + path_planner_fast.py 的 raw/greedy/local2opt/ortools 四档
   - **B. Pen baseline**：[baseline/pen_gcode_wrapper.py](baseline/pen_gcode_wrapper.py)（**待写**），thin-wrap [Painting-Robot/.../pen_gcode.py](Painting-Robot/my-art-style-app/utils/pen_action/pen_gcode.py) 的 `generate_official_style_nc`（centerline / contour 两种 extraction_mode）
   - 两个 wrapper 都用我们的 motion_params 估算耗时，并对接相同的 benchmark 集
3. **Benchmark 集**：50 张来自 `/data/hyj/result/`（text2img 20 + img2img 20 + face 10）的真实业务 PNG。同一张图同时跑 laser + pen，记录：
   - tool_up_distance / path_length / strokes / 预测时间（两种 dialect）
   - 同时 dump 可视化对比图（已有 [tools/visualize.py](tools/visualize.py)）
4. **真机验证（任选一个 dialect 跑就够）**：实测 vs 预测误差 <10% 是 Phase 0 通过判据。

**Phase 0 不引入任何新算法**，但产出物是 5 列对比表（laser-raw / laser-greedy / laser-local2opt / pen-centerline / pen-contour）。如果发现某档已经"够好"，Phase 2 不一定要做——这本身就是有价值的发现。

### Phase 1（第 2 周）— 让 pen 模式也用 local2opt

- pen_gcode 的 `greedy_reorder_strokes` 是最简贪心，没用 path_planner_fast 的 local2opt 或 ortools。
- 写一个小 patch：把 pen 模式的 reorder 也走 path_planner_fast.reorder_strokes(method='local2opt')。
- 在 benchmark 集上测增量：若 ≥10% → 建议线上直接切（不需要 ML，是免费的工程优化）。
- 这一步本身可能就够 ship 一个工程改进，**且不需要等 Phase 2**。

### Phase 2（第 3–6 周）— 端到端神经笔画生成器（6-15 重新定位）

**新的价值主张（pen_gcode 已存在的情况下）**：

我们不再"打败水平扫描线"——pen_gcode 已经做了 skeleton + merge + smooth，绘画质量上已经比 sketchnc 高得多。Phase 2 真正能增量带来的是：

1. **几何与排序联合优化**：pen_gcode 的 skeleton 提取是固定算法，无法为了节省空移把笔画端点挪 5mm；ML 模型可以。
2. **抽象/笔画数控制**：pen_gcode skeleton 化在保证语义前提下无法显著降笔画数；CLIPasso 风格的 N-stroke 可控简化能让"快速草图"成为可能。
3. **语义优先级学习**：先画脸再画身体、先画轮廓再画细节——pen_gcode 的 greedy 排序按距离贪心，不懂语义；学习模型可学到人类绘画顺序。
4. **跨 dialect 统一输出**：模型可输出 (stroke, power) 或 (stroke, z_state) 两种 dialect，做到"一个模型同时为 laser 和 pen 服务"。

**新的成功判据（高于之前的）**：
- 端到端绘制时间 ≤ **pen_gcode local2opt 增强版（Phase 1 产物）** 的 70%
- LPIPS 与目标图像距离比 pen baseline 小 ≥10%
- **可控笔画数**（用户能要 20 / 100 / 500 笔，模型质量平滑下降）

**实施**：
- **第 3–4 周**：实现 decoder、DiffVG 渲染模块、visual loss；用 CLIPasso teacher 数据 λ=0 预训，复现 CLIPasso 视觉质量；实现 time loss（按 Phase 0 标定的 F→mm/s 映射 + dialect-specific overhead：laser 用 laser_cmd_delay+polling，pen 用 Z 抬落笔+dwell）。
- **第 5–6 周**：λ 退火、curriculum、混合 text2img + img2img + face 数据集；多轮 ablation。**关键 ablation**：是否给 decoder 加 dialect-id embedding（同一模型分 laser/pen 两种推理）。
- **第 6 周末决策点**：是否达上述三项判据？否则走 Phase 4 fallback。

### Phase 3（第 7 周）— 真机集成与对比评测
- 笔画→双 dialect NC 生成、真机绘制（laser 和 pen 各跑一组）、完整对比表、用户研究。
- 关键对比（6 档）：
  1. laser-raw（sketchnc 无优化）
  2. laser-local2opt（线上现状）
  3. pen-greedy（pen_gcode 线上现状）
  4. **pen-local2opt（Phase 1 工程改进）**
  5. CLIPasso（纯视觉损失）+ POMO 排序
  6. **Phase 2 神经笔画**（dialect 各跑一次）

### Phase 4（第 8 周）— Fallback（如启用）
- 若 Phase 2 决策为负：CLIPasso 一次性生成笔画集合 + POMO 学排序（reward = −T_laser）。

---

## 关键文件清单（修正版，含现状标注）

### 已存在并保留（Phase 1 baseline 完成版）

| 路径 | 状态 | 用途 |
|---|---|---|
| [common/motion_model.py](common/motion_model.py) | ✅ 保留 | 梯形耗时模型，需扩展 `t_laser_toggle` 字段 |
| [common/stroke.py](common/stroke.py) | ✅ 保留 | Stroke polyline 数据结构 |
| [robot/ultraarm_iface.py](robot/ultraarm_iface.py) | ✅ 保留 | Mock + 真机接口；需加 `set_laser_power(pwm)` 方法 |
| [calibration/measure_motion.py](calibration/measure_motion.py) | ⚠️ 需扩展 | 加激光开关延迟测量、确认 F18 单位 |
| [tools/visualize.py](tools/visualize.py) | ✅ 保留 | matplotlib 对比图 |
| [eval/batch_benchmark.py](eval/batch_benchmark.py) | ⚠️ 改造 | 改为对比 `sketchnc_wrapper` 不同档位 |

### 已存在但当前 pipeline 不用（保留为备选实验）

| 路径 | 状态 | 说明 |
|---|---|---|
| [pipeline/png_to_svg.py](pipeline/png_to_svg.py) | 🔁 备选 | vtracer 封装；当前 pipeline 走 sketchnc 不走 vtracer。可留作"vector pipeline 对比实验"，但不是主线 |
| [baseline/svg_to_strokes.py](baseline/svg_to_strokes.py) | 🔁 备选 | 同上 |
| [baseline/tsp_solver.py](baseline/tsp_solver.py) | 🔁 备选 | 与 path_planner_fast.py 功能重叠；保留作算法对照 |
| [baseline/lkh_reorder.py](baseline/lkh_reorder.py) | 🔁 备选 | 同上 |
| [robot/gcode_writer.py](robot/gcode_writer.py) | ⚠️ pen 版 | 用 M3/M5 当 pen up/down 写的，**当前激光 pipeline 不能用**。需补写 `laser_gcode_writer.py` |
| [pipeline/run_pipeline.py](pipeline/run_pipeline.py) | 🔁 备选 | 串接的是 vtracer 路径 |

### 已存在且已写好（Phase 0 已完成部分）

| 路径 | 状态 | 说明 |
|---|---|---|
| [baseline/sketchnc_wrapper.py](baseline/sketchnc_wrapper.py) | ✅ 已写 | thin-wrap sketchnc.py + path_planner_fast.py（4 档：raw/greedy/local2opt/ortools）|
| [robot/laser_gcode_writer.py](robot/laser_gcode_writer.py) | ✅ 已写 | G0/G1 + M3/M5 + M21 PWM，对齐线上 laser dialect |

### 待新建（6-15 修正后）

| 路径 | 阶段 | 用途 |
|---|---|---|
| [baseline/pen_gcode_wrapper.py](baseline/pen_gcode_wrapper.py) | **Phase 0** | thin-wrap pen_gcode.py 的 generate_official_style_nc + extract_centerline/contour_strokes |
| [robot/pen_gcode_writer.py](robot/pen_gcode_writer.py) | **Phase 0** | G0/G1 + Z lift/drop + 变 F + pen_down_dwell，对齐线上 pen dialect |
| [tools/patch_pen_local2opt.py](tools/patch_pen_local2opt.py) | **Phase 1** | 给 pen_gcode 的 greedy 排序换成 path_planner_fast.local2opt（无 ML 工程改进）|
| [models/stroke_decoder.py](models/stroke_decoder.py) | Phase 2 | 自回归 Transformer Bezier + power_or_z + dialect_id 解码器 |
| [models/render.py](models/render.py) | Phase 2 | DiffVG 批量栅格化封装 |
| [losses/time_loss.py](losses/time_loss.py) | Phase 2 | 可微耗时模型（dialect-specific：laser 用 laser_cmd_delay+polling，pen 用 Z+dwell）|
| [losses/visual_loss.py](losses/visual_loss.py) | Phase 2 | LPIPS + L1 + 白底合成 |
| [train/pretrain_clipasso.py](train/pretrain_clipasso.py) | Phase 2 | 生成 CLIPasso teacher 数据并预训 decoder |
| [train/train_joint.py](train/train_joint.py) | Phase 2 | 主训练循环、λ 退火、curriculum、logging |
| [inference/stroke_to_nc.py](inference/stroke_to_nc.py) | Phase 3 | 笔画序列 → laser 或 pen NC（dialect 由 CLI 选）|
| [fallback/pomo_orderer.py](fallback/pomo_orderer.py) | Phase 4 only | POMO 笔画排序器 |

---

## Verification（修正版：对齐线上真实 baseline）

### 端到端测试流程
1. 跑 `calibration/measure_motion.py`，确认 `motion_params.json` 与真机一致（预测耗时与实测耗时误差 <10%）。**特别确认 F18 单位**。
2. 跑 `eval/batch_benchmark.py`，在 50 张真实业务 PNG 上跑全部 variant，**在真机上实测绘制时间**（不能只看模型预测）。

### Variant 对比表（修正版：5 档对齐线上）

| # | 方案 | 路径生成 | 排序 | 输出 |
|---|---|---|---|---|
| 1 | 线上现状 | sketchnc 横向扫描 | path_planner_fast `local2opt`（默认）| 激光 NC |
| 2 | OR-Tools 全局 | sketchnc 横向扫描 | path_planner_fast `ortools`（已存在但默认关）| 激光 NC |
| 3 | 矢量化对照（备选）| vtracer + 我的 baseline/tsp_solver | OR-Tools | pen-style gcode（仅算法对照，不上真机）|
| 4 | **本方案 Phase 2** | 神经笔画生成器（学习的笔画 + 排序 + 方向 + 功率）| 内置 | 激光 NC |
| 5 | Phase 4 fallback | CLIPasso 笔画 | POMO 学排序 | 激光 NC |

### 指标
- **端到端绘制时间（秒）**：真机实测；预测 vs 实测误差是 Phase 0 标定质量的核心指标。
- **`tool_up_distance`**（项目说明 §11.3 已有现成度量）：激光关闭时的空移距离，论文 headline。
- **`path_length`**：激光开启时的有效绘制距离。
- **stroke 数量**：越少越快（且更接近人类绘画）。
- **视觉质量**：LPIPS / CLIP 与"目标图像"（text2img 阶段输出）的相似度 + 5 评测人主观盲评 50 对。
- **激光 on/off 切换次数**：越少越快（替代原"抬笔次数"的指标）。

### 期望 headline
本方案的端到端绘制时间 ≤ 线上现状的 **50%**，**且** LPIPS 与目标图像距离比线上方案小 ≥10%（即视觉更像目标）。

### 诚实报告
失败用例（如 1-stroke 退化输出、彩色细节丢失等）必须收录在评测报告里。

---

## 已被刻意排除的方案（附理由，修正版）

- **纯扩散模型生成笔画几何**：算力贵、推理慢；留到 v2 再考虑。
- **从头 RL（端到端 REINFORCE）**：视觉损失天然可微，RL 只在 fallback 的离散排序子问题中使用。
- **替换 TeleStyle / Infinity**：scope creep；图像生成阶段由独立的 TeleStyle 蒸馏工作流处理（见 [2026-06-11-telestyle-distillation-design.md](2026-06-11-telestyle-distillation-design.md)），本方案只动 sketchnc + path_planner 两个模块。
- **替换 sketchnc.py 但保留 path_planner_fast**（仅做更好的笔画提取，不做联合排序）：能做但收益受限——几何与排序耦合优化才是关键。
- **关节空间时间模型**：P340 在画纸平面上腕部锁定，等效 2-DOF 笛卡儿规划；关节空间会加 ~10× 计算只换 5% 精度提升，不值。
- **变长 polyline / 直线笔画**：cubic Bezier 在参数效率（每条 8 维 vs 长 polyline 的 2N 维）和曲线表达力上更优；直线笔画要 3–5× 笔数才能达到同等质量，反而拖累总耗时。
- **改造 agent / call_draw_new.py 的 mode 路由 bug**：与本方案无关；建议作为独立小修单独提单。

---

## 推理时间收支表（修正版，分 text2img / img2img 两路）

### text2img 路径（agent 当前默认）

| 阶段 | 当前 pipeline | 本方案 |
|---|---|---|
| ASR | ~0.3s | ~0.3s |
| Infinity T2I | ~2s | ~2s |
| sketchnc 二值化 + 扫描线提取 | ~0.3s | — |
| path_planner_fast (local2opt) | ~0.5–2s | — |
| **神经笔画生成器（前馈推理）** | — | **~2.5s** |
| 机器人激光绘制 | **N 分钟** | **N/2 分钟（目标）** |
| **总计** | ~3–4s + N 分钟 | ~5s + N/2 分钟 |

### img2img 路径

| 阶段 | 当前 pipeline | 本方案（蒸馏未做时） | 本方案（蒸馏完成后） |
|---|---|---|---|
| TeleStyle 推理 | **~30s**（最大瓶颈）| ~30s | **~2s**（LiteSketcher）|
| sketchnc + path_planner | ~1–2s | — | — |
| 神经笔画生成器 | — | ~2.5s | ~2.5s |
| 激光绘制 | **N 分钟** | **N/2 分钟** | **N/2 分钟** |
| **总计** | ~31s + N 分钟 | ~33s + N/2 分钟 | **~5s + N/2 分钟** |

img2img 路径上，**只做本方案而不上蒸馏，前段会从 31s 上涨到 33s**（神经笔画推理 +2.5s）；机械臂提速能否抵消取决于 N（N≥10s 就回本）。**所以工程上应优先推 TeleStyle 蒸馏**，蒸馏完后再叠加本方案获得最大收益。

**对比若错误地直接套 CLIPasso 推理**：每张图前段会额外加 ~6 分钟优化，总耗时反而增加。这就是为什么必须做 amortized feedforward 而不是 per-image optimization。

---

## 主要风险（按严重程度排序）

1. **L_time 梯度信号过弱，λ 调参塌成纯视觉或单笔输出**。缓解：λ 退火 + 梯度量级监控 + fallback。
2. **方向 Gumbel 学不动**（梯度只来自 L_time）。缓解：方向 logit 单独 optimizer + 更高 LR；监控翻转率。
3. **预测耗时 ≠ 真机耗时**（gcode 解释器、缓冲、抬笔沉降）。缓解：积极标定、必要时加 per-trajectory 学习型偏置。
4. **Autoregressive 推理慢**（256 笔 × 10ms = 2.5s）。可接受（绘画本身要分钟级）；必要时改并行采样 + rejection。
5. **训练数据分布偏移**：text2img（Infinity 彩色）与 img2img（TeleStyle 彩色线稿化）两种来源风格差别大，混合训练可能让模型学到一个"平均风格"反而都不像。缓解：要么分两个 checkpoint，要么加 source-id embedding 给模型显式条件。
6. **DiffVG 在 512×512 + 256 笔下显存爆**。缓解：gradient checkpointing、训练用 256×256。
7. **F18 单位不明**：当前 `sketchnc.py` 默认 `feed_rate=18.0` 没注释单位（mm/s 还是 mm/min？标准 gcode 是 mm/min，但 18 mm/min ≈ 0.3 mm/s 对激光绘制太慢，反而 18 mm/s 更合理）。整个时间预算依赖这个常数，**Phase 0 标定必须实测确认**，不要假设。
8. **与蒸馏工作的协调**：本方案 Phase 2 启动如果太早，可能浪费算力训出基于慢 TeleStyle 输出的模型；如果太晚，进度受阻。建议蒸馏出 LiteSketcher 第一版能跑通后再正式启动 Phase 2 训练。

---

## 可核验的关键参考文献（请自行打开核验）

- CLIPasso：[arxiv.org/abs/2202.05822](https://arxiv.org/abs/2202.05822) / [github.com/yael-vinker/CLIPasso](https://github.com/yael-vinker/CLIPasso)
- Paint Transformer：[arxiv.org/abs/2108.03798](https://arxiv.org/abs/2108.03798)
- Stylized Neural Painter：[arxiv.org/abs/2011.08114](https://arxiv.org/abs/2011.08114)
- Learning to Paint (Huang ICCV 2019)：[arxiv.org/abs/1903.04411](https://arxiv.org/abs/1903.04411)
- Attention Model for TSP (Kool 2019)：[arxiv.org/abs/1803.08475](https://arxiv.org/abs/1803.08475)
- POMO：[arxiv.org/abs/2010.16011](https://arxiv.org/abs/2010.16011)
- DIFUSCO：[arxiv.org/abs/2302.08224](https://arxiv.org/abs/2302.08224)
- DiffVG：[people.csail.mit.edu/tzumao/diffvg/](https://people.csail.mit.edu/tzumao/diffvg/) / [github.com/BachiLi/diffvg](https://github.com/BachiLi/diffvg)
- FRIDA 机器人画家：[arxiv.org/abs/2210.00664](https://arxiv.org/abs/2210.00664)
- LKH-3 求解器：[webhotel4.ruc.dk/~keld/research/LKH-3/](http://webhotel4.ruc.dk/~keld/research/LKH-3/)
- UltraArm P340 产品页：[docs.elephantrobotics.com/docs/ultraArm/1-BriefIntroduction/2-Product/1-UltraArmP340/1-UltraArm_P340.html](https://docs.elephantrobotics.com/docs/ultraArm/1-BriefIntroduction/2-Product/1-UltraArmP340/1-UltraArm_P340.html)
- UltraArm Python API：[docs.elephantrobotics.com/docs/ultraArm/3-HowToUseultraArm/2-SoftwareControl/4-Python/2-PythonAPI.html](https://docs.elephantrobotics.com/docs/ultraArm/3-HowToUseultraArm/2-SoftwareControl/4-Python/2-PythonAPI.html)
- TeleStyle（Tele-AI）：[huggingface.co/Tele-AI/TeleStyle](https://huggingface.co/Tele-AI/TeleStyle)（本地 `TeleStyle/telestyleimage_inference.py`）
- Qwen-Image-Edit-2509：[huggingface.co/Qwen/Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509)
- Qwen-Image-Lightning 4-step：[huggingface.co/lightx2v/Qwen-Image-Lightning](https://huggingface.co/lightx2v/Qwen-Image-Lightning)
- Infinity bitwise visual autoregressive：[github.com/FoundationVision/Infinity](https://github.com/FoundationVision/Infinity)
- 项目内文档：[项目说明.md](项目说明.md)（含远端代码路径与方法细节）、[2026-06-11-telestyle-distillation-design.md](2026-06-11-telestyle-distillation-design.md)（蒸馏方案）

**注**：本会话沙箱无外网访问权限，以上 URL 是我基于训练知识给出的常用入口；论文 arxiv ID 与 GitHub 仓库名我有较高把握，但页面具体内容请自行打开核验。如需我从某个站点抓取具体数据，需要在能联网的环境再跑一次。
