# TeleStyle 单风格蒸馏设计文档

**日期**：2026-06-11
**目标**：把绘画机器人 pipeline 中 TeleStyle 图生图模块的推理时间从 ~30 s/张降到 1-2 s/张
**方法**：用 TeleStyle 自身当 teacher，蒸馏出一个单风格、单图输入的轻量学生模型 LiteSketcher

---

## 1. 背景与动机

### 1.1 当前实现
TeleStyle 在远端服务器上的部署（参考 `项目说明.md` §5）：
- **底座**：Qwen-Image-Edit-2509（~20B 参数 DiT）
- **LoRA 1**：`diffsynth_Qwen-Image-Edit-2509-telestyle.safetensors`（赋予 sketch 风格能力）
- **LoRA 2**：`diffsynth_Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors`（采样步数压到 4 步）
- **服务入口**：`/data/hyj/merge/telestyle_service.py`，单 GPU 串行（`INFER_LOCK`）
- **推理性能**：热启动 4 步 ~30–36 s/张；冷启动 3–7 分钟

### 1.2 业务侧的关键简化条件
当前 `telestyle_service.py` 的所有调用都共享三个固定输入：
- `prompt` 恒为 `"convert to sketch style"` 类
- `style_ref` 恒为 `/data/yy/TeleStyle/styleiamge/result_v3.png`
- 输出最终被 `sketchnc.py` 二值化后提取扫描线送机械臂

这意味着我们**实际只用了 TeleStyle 通用图生图能力的一个非常窄的切片**，并且下游会把彩色/细节信息全部丢掉，给我们留下了相当大的视觉质量降级空间。

### 1.3 选定方向
**B-a：PixArt-Σ 0.6B + image conditioning + 1-step 蒸馏**
- 学生模型 ~750M 参数（PixArt-Σ DiT 600M + ControlNet 风格条件分支 150M）
- 目标推理时间：1-2 s/张
- 参数压缩 ~27×，速度提升 15-30×

为什么不是其他选项：
- **保守优化 A**（量化+kernel）只能把 30s 压到 6-10s，对交互体验不够
- **激进的 image-to-line-art 小网络 C** 质量风险高，且 diffusion 在分布外样本上更鲁棒
- **直接对 Qwen-Image-Edit 剪枝** 即便砍 60% 仍有 5-8B，加速比有限

---

## 2. 设计原则

1. **不动现有 telestyle_service.py**：新建并行服务 `lite_telestyle_service.py`，原模型保留为"高质量模式"备份，便于 A/B 与回滚。
2. **下游 NC 路径指标为准**：所有质量评估以 `sketchnc.py` 流水线产出的 `tool_up_distance / 总线段数 / path_length` 为红线，视觉相似度只做诊断。
3. **离线常量化**：固定 prompt 的 text embedding 和（如启用）style reference 的 latent 都离线一次性算好，存成 `.pt` 文件加载，运行时不再带 T5 / 不再过 style branch。
4. **VAE 不重训**：直接复用 PixArt-Σ 的 SDXL-VAE，节省训练成本。
5. **分阶段交付**：Stage 1 distill 必做；Stage 2 GAN 微调留作"看 Stage 1 结果再决定"。

---

## 3. 总体架构

```
┌──────────────────────────────────────────────────────────┐
│  TeacherFreeze (一次性离线)                                │
│  TeleStyle full → 生成 8k–15k (content, sketch) 配对      │
└──────────────────────┬───────────────────────────────────┘
                       │
                       ▼ 训练数据
┌──────────────────────────────────────────────────────────┐
│  LiteSketcher (online, 1–2s / image)                      │
│                                                           │
│   content_ref                                             │
│       │                                                   │
│       ▼                                                   │
│   ┌─────────┐    ┌──────────────┐    ┌──────────────┐   │
│   │ VAE enc │ ─▶│ PixArt-Σ 0.6B│ ─▶│ VAE decode   │   │
│   │ (frozen)│    │ DiT + image  │    │ (frozen)     │   │
│   └─────────┘    │ conditioning │    └──────┬───────┘   │
│   缓存的 prompt   │ 1-step 蒸馏  │           ▼            │
│   embedding ─────▶              │       sketch.png       │
│   缓存的 style   └──────────────┘                         │
│   latent (常量, 可选)                                      │
└──────────────────────────────────────────────────────────┘
```

四个解耦阶段：**数据生成 → latent 缓存 → 蒸馏训练 → 部署评估**。每个阶段独立 checkpoint，可单独重跑。

---

## 4. 数据生成 pipeline

### 4.1 数据组成（目标 12,000 对）

| 来源 | 数量 | 用途 |
|---|---|---|
| COCO + OpenImages 自然图 | 5,000 | 多样性、泛化能力 |
| Infinity 历史输出 (`/data/hyj/result/`) | 4,000 | 贴近文生图后接图生图的分布 |
| 业务积累 input.png | 3,000 | 贴近线上图生图请求的真实分布 |

### 4.2 生成脚本（伪代码）

文件：`TeleStyle/lite/data/build_distill_set.py`

```python
from telestyle_inference_server import ImageStyleInference
import json, os, glob

FIXED_PROMPT = "convert to sketch style"
FIXED_STYLE_REF = "/data/yy/TeleStyle/styleiamge/result_v3.png"
OUT_ROOT = "/data/hyj/distill_data"

def main():
    teacher = ImageStyleInference()
    contents = collect_content_paths()  # 三类来源混合
    records = []
    for idx, c in enumerate(contents):
        try:
            img = teacher.inference(
                prompt=FIXED_PROMPT,
                content_ref=c,
                style_ref=FIXED_STYLE_REF,
                seed=123 + idx,
                num_inference_steps=4,
                minedge=768)
            sketch_path = f"{OUT_ROOT}/sketches/{idx:06d}.png"
            img.save(sketch_path)
            records.append({"content": c, "sketch": sketch_path, "seed": 123 + idx})
        except Exception as e:
            log_skip(idx, c, e)
    write_jsonl(records, f"{OUT_ROOT}/pairs.jsonl")
```

### 4.3 时间与资源

- 单卡 4090 ~30s/张 × 12,000 = ~100 小时
- 双卡并发（一卡一进程，不同 idx range）→ **~50 小时 ≈ 2 天**
- 期间另一进程可以同时跑 dev 与 unit test

### 4.4 质量管控

生成后离线扫描，剔除明显坏的样本：
- 二值化后 black pixel ratio < 0.005 或 > 0.5（全白/全黑）
- 连通域数量 < 3（无主体）
- 预期淘汰率 < 5%

### 4.5 数据目录约定

```
/data/hyj/distill_data/
    pairs.jsonl              # 元数据：{content, sketch, seed, src}
    sketches/000000.png      # teacher 输出
    sketches/000001.png
    ...
    latents/                 # 4.6 缓存的 VAE latent
        contents/000000.pt
        sketches/000000.pt
```

### 4.6 latent 缓存

训练前把 content 与 sketch 都过 SDXL-VAE encode 一次，存成 BF16 `.pt`。训练阶段直接读 latent，跳过 VAE，省 ~30% 训练时间。

文件：`TeleStyle/lite/data/cache_latents.py`

---

## 5. 学生模型架构（LiteSketcher）

### 5.1 主干

**PixArt-Σ 0.6B DiT**（公开权重，HuggingFace `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS`）
- 28 个 transformer block，hidden dim 1152
- 输入：noise latent + text embedding
- 输出：predicted clean latent

### 5.2 条件注入设计

| 条件 | 类型 | 注入方式 |
|---|---|---|
| `prompt`（固定）| text | 离线 T5 编码后作为常量 tensor 加载，注入到原 cross-attention 位置 |
| `style_ref`（固定，**可选**）| latent | 通过 SDXL-VAE 编码后作为常量 latent 加载（若启用） |
| `content_ref`（变量）| image | **ControlNet 风格 side branch**：trainable copy of 前 14 个 DiT block + zero-conv 输出加到主干 |

**style condition 启用与否在 Stage 1 训完后通过消融实验决定**：
- 训两个 student（with/without style cond），各跑半数 epoch
- 比较 NC 指标，选优胜者

### 5.3 ControlNet side branch 结构

参考 ControlNet 原论文：
- 复制 PixArt-Σ 前 14 个 block 作为可训练初始化
- 每个 side block 输出经过一个 `zero-conv`（初始化为 0 的 1×1 conv）
- 加到主干对应 block 的输出上

**可训练 / 冻结部署**（明确以避免歧义）：
- **Frozen**：SDXL-VAE encoder/decoder、（离线缓存好的）prompt T5 embedding 张量、（若启用）style latent 张量
- **Trainable**：PixArt-Σ 主干 28 个 DiT block 全部 + ControlNet side branch 14 个 block 全部
  - 原因：蒸馏目标（sketch）偏离原 T2I 自然图分布较远，主干需要配合调整；纯 LoRA 拟合预期不够

### 5.4 1-step 蒸馏目标

参考 DMD2 / Hyper-SD 思路的简化版：
- 训练时 student 输入 `t = T`（接近纯噪声的时间步）+ image condition
- target 是 teacher 4 步采样的最终 latent `z_teacher`
- 损失：
  ```
  L = λ₁ · MSE(z_pred, z_teacher) + λ₂ · LPIPS(decode(z_pred), sketch_gt_image)
  λ₁ = 1.0, λ₂ = 0.5  (初始值，根据收敛调整)
  ```

### 5.5 显存预算（单卡 4090 24GB，bs=4）

| 组件 | BF16 显存 |
|---|---|
| Student model (含 ControlNet) | 1.5 GB |
| AdamW optimizer state | 6.0 GB |
| Gradient | 1.5 GB |
| VAE (frozen, 仅 forward) | 0.4 GB |
| Activation (grad checkpoint) | ~6 GB |
| **小计** | **~15 GB** ✓ |

留 ~9 GB 余量给 buffer / cudnn workspace / 偶发 OOM 防护。

---

## 6. 蒸馏训练 pipeline

### 6.1 目录布局

```
TeleStyle/lite/
    __init__.py
    model/
        litesketcher.py          # 学生模型主类
        controlnet_branch.py     # 条件分支
        loss.py                  # MSE + LPIPS + (可选) GAN
    data/
        build_distill_set.py     # 用 teacher 生成数据
        dataset.py               # PairDataset
        cache_latents.py         # VAE 预编码
    train/
        train_distill.py         # Stage 1 入口
        train_gan_finetune.py    # Stage 2（可选）
        config_stage1.yaml
        config_stage2.yaml
    infer/
        lite_telestyle_inference.py
    service/
        lite_telestyle_service.py
    eval/
        compare_with_teacher.py
    weights/                     # 训练产物（gitignore）
    README.md
```

### 6.2 Stage 1：蒸馏预训练

**配置**：
- 数据：12,000 pairs，划分 11,500 train / 500 val
- batch size：4 per GPU × 2 GPU (DDP) = effective 8
- learning rate：1e-4（AdamW，beta=(0.9, 0.999)，wd=0.01）
- warmup：1,000 steps linear
- schedule：cosine decay over 50 epochs
- 总 steps：~70,000（11,500 / 8 × 50）
- mixed precision：BF16
- gradient checkpointing：开

**Loss 配比**：
```
total_loss = 1.0 * mse_latent + 0.5 * lpips_pixel
```

**评估频率**：
- 每 epoch 算 val loss
- 每 5 epoch 跑一次小规模 NC 路径评估（10 张 holdout），记录 `tool_up_distance` 趋势

**预期时长**：
- 单卡 4090，bs=4，BF16，0.6B 模型 ~1s/step
- 70,000 steps ≈ 19 小时
- 双卡 DDP（同步开销 ~15%）≈ **22 小时实际**

### 6.3 Stage 2：对抗微调（可选）

仅当 Stage 1 后输出明显模糊导致 NC 线段数下降 > 20% 时启用。

- 加 PatchGAN discriminator（70×70 receptive field）
- loss：Stage 1 loss + 0.1 × GAN loss
- 训 10 epoch ≈ **5-6 小时**

### 6.4 工程要点

- **预编码 latent**：训练前一次性把所有 content/sketch 过 VAE，存 `.pt`，训练 DataLoader 不再过 VAE
- **不缓存 noise**：每 batch 重新采样
- **checkpoint 策略**：每 epoch 存最近 2 个 `last_*.ckpt`；每 5 epoch 单独存 `epoch_*.ckpt`（防覆盖、可回滚）
- **EMA**：student 维持 EMA 权重（decay=0.999），最终用 EMA 做推理
- **复现**：固定 seed、记录 git commit、保存 config yaml 到 ckpt 目录

---

## 7. 部署设计

### 7.1 推理接口

文件：`TeleStyle/lite/infer/lite_telestyle_inference.py`

```python
class LiteSketcherInference:
    def __init__(self, ckpt_path: str, device: str = "cuda"):
        # 加载 student model + EMA 权重
        # 加载 frozen SDXL-VAE
        # 加载离线缓存的 prompt embedding (.pt)
        # 加载（可选的）style latent (.pt)
        ...

    def inference(self, content_ref: str, seed: int = None) -> Image:
        # 1) 加载并预处理 content_ref，resize 到 768×768（保持长宽比 pad）
        # 2) VAE encode → content_latent (4, 96, 96)
        # 3) 采样 noise (4, 96, 96)
        # 4) student 1-step forward(noise, content_latent, prompt_emb, style_lat)
        # 5) VAE decode → PIL Image
        # 6) 返回
```

对比原 `ImageStyleInference.inference(prompt, content_ref, style_ref, seed, num_inference_steps, minedge)`，参数从 6 个减为 2 个。

### 7.2 服务 daemon

文件：`TeleStyle/lite/service/lite_telestyle_service.py`

仿照现有 `telestyle_service.py` 结构：
- `INFER_LOCK` 单 worker 串行
- 启动时 `ensure_model()` + warmup
- 消费 RabbitMQ 队列 `lite_telestyle_queue`
- 读 `/data/hyj/result/{request_id}/input.png`
- 写 `/data/hyj/result/{request_id}/style.png`（与原服务文件名一致，保持下游零改动）

### 7.3 backend 路由改动

文件：`/data/hyj/merge/merged_backend.py`（极小改动）

新增 mode：
```python
if request.mode == "img2img_lite":
    publish_to_queue("lite_telestyle_queue", request_id)
elif request.mode == "img2img":
    publish_to_queue("telestyle_queue", request_id)  # 原路径保留
```

前端切换：
- agent_go_gui 默认走 `img2img_lite`
- 提供调试 toggle 走 `img2img`（teacher）做对比

### 7.4 部署对照表

| 队列 | Worker | 速度 | 角色 |
|---|---|---|---|
| `telestyle_queue` | telestyle_service.py（原）| ~30 s | 高质量模式 / 备份 / 回滚 |
| `lite_telestyle_queue` | lite_telestyle_service.py（新）| ~1-2 s | 默认 |

### 7.5 启动脚本改动

`/data/hyj/merge/run_all_tmux_merged.sh` 增加一个 tmux 窗口：
- `lite_telestyle`：在 telestyle 环境中运行 `python lite_telestyle_service.py`
- GPU 分配：服务器现有 2 张 4090（GPU 0 给 text2img，GPU 1 给 telestyle）。lite 模型体积小（~1.5 GB），与 telestyle 共用 `CUDA_VISIBLE_DEVICES=1`，两者通过 `INFER_LOCK` 串行使用显存（互不竞争，因为 lite 上线后 telestyle 基本只作回滚备用）
- 若后续上第三张卡，再迁移到 `CUDA_VISIBLE_DEVICES=2`

---

## 8. 评估与验收

### 8.1 红线指标（任一不达标都不上线）

| 指标 | 阈值 | 测量方式 |
|---|---|---|
| 推理速度 | < 3 s/张（含 I/O 与预处理）| service 端日志 + benchmark 50 张 |
| `tool_up_distance` 增加 | < 15% vs teacher | sketchnc compute_metrics 平均值 |
| 总线段数变化 | < 20% vs teacher | sketchnc 输出 stroke 数 |
| 端到端机械臂总耗时 | ≤ teacher 流水线 | 真实绘制时间（或模拟器估算）|

### 8.2 辅助指标（诊断用，不设硬门槛）

- LPIPS(lite_output, teacher_output) — 视觉相似度
- DINOv2 cosine similarity — 语义保持度
- 人眼盲评 50 张：lite vs teacher 并排，1-5 分制打分

### 8.3 评估脚本

文件：`TeleStyle/lite/eval/compare_with_teacher.py`

```python
def main():
    test_set = load_holdout(n=50)  # 业务数据外
    rows = []
    for content in test_set:
        sketch_t = teacher.inference(content)
        sketch_l = lite.inference(content)
        nc_t = run_sketchnc_pipeline(sketch_t)
        nc_l = run_sketchnc_pipeline(sketch_l)
        rows.append({
            "content_id": content.id,
            "tool_up_t": nc_t.tool_up_distance,
            "tool_up_l": nc_l.tool_up_distance,
            "tool_up_delta_pct": (nc_l - nc_t) / nc_t * 100,
            "strokes_t": nc_t.strokes,
            "strokes_l": nc_l.strokes,
            "strokes_delta_pct": (nc_l - nc_t) / nc_t * 100,
            "path_length_t": nc_t.path_length,
            "path_length_l": nc_l.path_length,
            "lpips": compute_lpips(sketch_t, sketch_l),
            "dinov2_sim": compute_dinov2_sim(sketch_t, sketch_l),
        })
    write_csv(rows, "eval/report.csv")
    write_markdown_summary(rows, "eval/report.md")
```

### 8.4 回滚机制

部署后保留 1 周观察期：
- 业务请求实时双跑（lite 主路径 + teacher 阴影模式）
- 持续记录 NC 指标差值
- 任一指标恶化超阈值 → merged_backend 一键切回 `telestyle_queue`

---

## 9. 时间表与里程碑

两周排程（双卡 4090，今天起算约 2026-06-12 启动）：

| Day | 任务 | 输出 |
|---|---|---|
| 1 | 环境搭建、目录脚手架、cache prompt embedding | `lite/` 骨架就绪 |
| 2-3 | Teacher 数据生成（双卡并发）| 12,000 对 pair |
| 3 | cache latents（VAE 编码 + 存 .pt）| `latents/*.pt` |
| 4-6 | Stage 1 distill 训练（DDP 双卡）| `weights/stage1_*.ckpt` |
| 7 | 评估、决定是否上 Stage 2 | `eval/stage1_report.md` |
| 8-9 | （可选）Stage 2 GAN 微调 | `weights/stage2_*.ckpt` |
| 10 | 接入 lite_telestyle_service.py | 服务上线 |
| 11-12 | A/B 评估、调阈值、写验收报告 | `eval/final_report.md` |
| 13-14 | 缓冲日 / bug fix / 文档完善 | — |

**关键里程碑**：
- M1（Day 3）：12k pair 数据生成完毕
- M2（Day 6）：Stage 1 训练完毕
- M3（Day 10）：lite 服务上线
- M4（Day 12）：验收报告产出

---

## 10. 风险与应对

| 风险 | 概率 | 影响 | 应对 |
|---|---|---|---|
| ControlNet 分支结构保持差 | 中 | 高 | 加深 side branch / 提高 cond scale / 引入 edge map 辅助 loss |
| 1-step 采样质量崩 | 中 | 高 | 退回 2-step；加 Stage 2 GAN |
| Teacher 输出风格不一致（多 seed 抖动）| 低 | 中 | 同一 content 用多 seed 取平均；或固定 seed |
| 业务输入分布与训练集 mismatch | 中 | 中 | 业务数据占 25% 训练集；持续收集 hard case 进 v2 |
| 4090 显存超限 | 低 | 低 | 减 batch 到 2 + grad accumulation；已有 9 GB buffer |
| 评估 holdout 数据获取困难 | 低 | 中 | 用 COCO val + 业务最近 30 天 input.png 抽样 |
| Stage 1 收敛慢，时间超预算 | 中 | 中 | 缩短 schedule 到 30 epoch；优先用 NC 指标判收敛而非 loss |

---

## 11. 不在本期范围内（YAGNI）

明确不做以下事情，避免 scope creep：

- **多风格切换**：仅 sketch 一种风格。如未来需要 watercolor / line-art，蒸馏新的 lite 模型 v2，与现有 v1 并存
- **任意 style_ref 输入**：style 永远固化为常量；想自由换风格走原 `telestyle_queue`
- **video stylization**：本期只做 image
- **训 v2 SDXL-Turbo 量级模型**：先看 0.6B 是否够，再决定是否再压
- **INT8 量化**：先验证 BF16 推理速度，达标就不做量化
- **重训 VAE**：直接复用 SDXL-VAE
- **从头训新 backbone**：复用 PixArt-Σ 预训权重
- **改动现有 telestyle_service.py**：完全新建并行服务

---

## 附录 A：关键文件位置

| 资源 | 路径 |
|---|---|
| 本设计文档 | `docs/superpowers/specs/2026-06-11-telestyle-distillation-design.md` |
| 原 TeleStyle 本地代码 | `TeleStyle/telestyleimage_inference.py` |
| 远端 telestyle service | `/data/hyj/merge/telestyle_service.py` |
| 远端 telestyle 推理脚本 | `/data/hyj/telestyle/telestyle_inference_server.py` |
| 项目说明（含部署细节）| `项目说明.md` |
| sketchnc pipeline | `/data/hyj/home/huyongjie/program/my-art-style-app/utils/laser_action/sketchnc.py` |
| path planner | `/data/hyj/home/huyongjie/program/my-art-style-app/utils/path_planner_fast.py` |

## 附录 B：参考方法

- ControlNet 条件注入：Zhang et al. 2023, "Adding Conditional Control to Text-to-Image Diffusion Models"
- 1-step 蒸馏：Yin et al. 2024 (DMD2), Ren et al. 2024 (Hyper-SD)
- PixArt-Σ 底座：Chen et al. 2024, "PixArt-Σ: Weak-to-Strong Training of Diffusion Transformer for 4K Text-to-Image Generation"
- LPIPS：Zhang et al. 2018, "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric"
- DINOv2：Oquab et al. 2023
