# FewStepRL + ReSeed 配对实验

本目录是在不修改 `fewsteprl-sd35-main/` 与 `ReSeed/` 源码的前提下，为二者提供的**树外适配层**。它用于比较 Stage-3 RL FewStepRL 模型在启用和不启用 ReSeed 首区间残差偏置适配器时的效果。

实验采用严格配对设计：每一组 `(prompt, seed)` 在 `baseline` 和 `reseed` 两个分支中使用完全相同的初始 latent。ReSeed 只在第 0 个采样区间启用，在第 1--3 个区间关闭。训练适配器时，学生模型主干以及 Stage 1/2/3 的全部 LoRA 参数均保持冻结。

## 为什么必须重新训练适配器

ReSeed 官方发布的 SD3.5 适配器针对作者自己的 DMD 学生模型，不能直接用于 FewStepRL/AnyFlow 的 Stage-3 检查点。必须针对实验中实际使用的 Stage 1 + Stage 2 + Stage 3 检查点组合重新训练适配器。

## 环境准备

进入 FewStepRL 的运行环境，然后安装官方 ReSeed 图像模块：

```bash
pip install -e ReSeed/image --no-deps
```

复制并修改示例配置 `fewsteprl_reseed/configs/example.yaml`。配置中的路径既可以是绝对路径，也可以是相对于命令运行目录的相对路径。

## 1. 训练首步适配器

先运行少量步数进行冒烟测试：

```bash
python fewsteprl_reseed/train_adapter.py \
  --config fewsteprl_reseed/configs/example.yaml --max-steps 10
```

确认无误后运行完整训练：

```bash
python fewsteprl_reseed/train_adapter.py \
  --config fewsteprl_reseed/configs/example.yaml
```

## 2. 生成配对 A/B 样本

```bash
python fewsteprl_reseed/compare_generate.py \
  --config fewsteprl_reseed/configs/example.yaml \
  --adapter outputs/fewsteprl_reseed/adapter/checkpoint-2000
```

输出包含 `baseline/`、`reseed/`、`manifest.jsonl`、`run_metadata.json` 和配对联系表（contact sheets）。该过程不会修改训练源码或原始检查点。

## 3. 评估同一 Prompt 内的多样性

安装可选的评估依赖：

```bash
pip install lpips transformers
```

执行评估：

```bash
python fewsteprl_reseed/evaluate.py \
  --manifest outputs/fewsteprl_reseed/compare/manifest.jsonl \
  --output outputs/fewsteprl_reseed/compare/metrics.csv
```

评估器会按 prompt 和实验分支分别报告平均两两 LPIPS 距离与 DINO 余弦距离。这两个指标衡量的是多样性，而不是图像质量。由于 ReSeed 可能提高多样性却降低偏好分数或文本对齐度，还应使用 PickScore、HPS 或 GenEval2 等指标单独比较质量。

## 结果解读

- 核心对比量为 `reseed - baseline`，并按 prompt 与 seed bank 严格配对。
- 不要将奖励标准差直接当作视觉多样性。
- 不要把公开的 ReSeed DMD 适配器用于 FewStepRL 检查点。
- 教师模型是普通 SD3.5-Medium；学生模型使用 FewStepRL 的四区间移位 FlowMap 及其 `(t,r)` 条件。
- 在使用真实 GPU 完成冒烟测试、确认本地检查点格式和显存预算之前，此集成应视为实验性实现。

---

# FewStepRL + ReSeed paired experiment (English)

This directory is an **out-of-tree adapter** between the unmodified
`fewsteprl-sd35-main/` and `ReSeed/` source trees.  It tests a Stage-3 RL
FewStepRL model with and without a ReSeed first-interval residual-bias adapter.

The comparison is paired: every `(prompt, seed)` uses the exact same initial
latent for `baseline` and `reseed`.  ReSeed is enabled only for interval 0 and
disabled for intervals 1--3.  The student backbone and all Stage 1/2/3 LoRA
parameters remain frozen while the adapter is fitted.

## Why an adapter must be trained

The released ReSeed SD3.5 adapter belongs to the authors' own DMD student.  It
is not valid for a FewStepRL/AnyFlow Stage-3 checkpoint.  Train a new adapter
against the exact Stage 1 + Stage 2 + Stage 3 checkpoint prefix being tested.

## Setup

Use the FewStepRL environment, then install the official ReSeed image package:

```bash
pip install -e ReSeed/image --no-deps
```

Copy and edit the example config. All paths may be absolute or relative to the
directory from which the command is run.

## 1. Fit the first-step adapter

Smoke test first:

```bash
python fewsteprl_reseed/train_adapter.py \
  --config fewsteprl_reseed/configs/example.yaml --max-steps 10
```

Full run:

```bash
python fewsteprl_reseed/train_adapter.py \
  --config fewsteprl_reseed/configs/example.yaml
```

## 2. Generate matched A/B groups

```bash
python fewsteprl_reseed/compare_generate.py \
  --config fewsteprl_reseed/configs/example.yaml \
  --adapter outputs/fewsteprl_reseed/adapter/checkpoint-2000
```

Outputs include `baseline/`, `reseed/`, `manifest.jsonl`, `run_metadata.json`,
and paired contact sheets. No training source or checkpoint is modified.

## 3. Measure within-prompt diversity

Install optional evaluation dependencies:

```bash
pip install lpips transformers
```

Then run:

```bash
python fewsteprl_reseed/evaluate.py \
  --manifest outputs/fewsteprl_reseed/compare/manifest.jsonl \
  --output outputs/fewsteprl_reseed/compare/metrics.csv
```

The evaluator reports mean pairwise LPIPS and DINO cosine distance per prompt
and variant.  These are diversity metrics, not quality scores.  Compare
quality separately (for example PickScore/HPS/GenEval2) because ReSeed can
increase diversity while reducing preference or text alignment.

## Interpretation

- Primary contrast: `reseed - baseline`, paired by prompt and seed bank.
- Do not treat reward standard deviation as visual diversity.
- Do not use the public ReSeed DMD adapter with a FewStepRL checkpoint.
- The teacher is ordinary SD3.5-Medium; the student uses FewStepRL's shifted
  four-interval FlowMap and its `(t,r)` conditioning.
- This integration is experimental until a real GPU smoke test confirms the
  exact local checkpoint formats and memory budget.
