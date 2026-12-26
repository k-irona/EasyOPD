# EasyOPD 中文指南

[English](README.md) · [配置文件](examples/config.yaml) · [贡献指南](.github/CONTRIBUTING.md)

EasyOPD 基于 [EasyR1](https://github.com/hiyouga/EasyR1) 和 [verl](https://github.com/volcengine/verl)。学生模型先生成回答，然后按下表中的方式计算训练信号。三种模式共用采样、策略更新和检查点流程。

| 模式 | 谁来打分 | 打分时能看到什么 | 示例默认每题采样数 |
| --- | --- | --- | --- |
| OPD 在策略蒸馏 | 独立的冻结教师模型 | 学生看到的原题和已生成的前缀 | 1 |
| OPSD 在策略自蒸馏 | 当前学生模型，关闭梯度 | 原题、参考答案和已生成的前缀 | 1 |
| GRPO 对照 | 任务奖励函数 | 同题的多份回答和任务标签 | 4 |

## 先用 CPU 检查

在仓库根目录运行，建议使用独立的 Python 环境。检查启动脚本需要 Bash，Windows 可使用 Git Bash。

```bash
python -m pip install -r .github/requirements-test.txt
python -m pytest -q tests --ignore=tests/test_dataset.py
```

安装依赖后，这组用例可离线运行。`tests/test_opd.py` 在本地构建两个不同大小的小型 Qwen2 模型，保存并加载教师权重，比较逐 token 打分，再执行一次学生更新。测试模拟 GPU 分片和采样服务。验证真实的 Qwen2.5-VL 分词器、处理器及 Geometry3K 数据时可单独运行 `python -m pytest -q tests/test_dataset.py`，首次运行需要联网。

## 启动独立教师 OPD

正式训练使用 Linux、CUDA、PyTorch、vLLM 和 FlashAttention。环境准备见[英文说明](README.md#training-environment-and-inherited-tools)。示例使用两张 GPU，张量并行度为 2。默认学生为 Qwen2.5-VL-3B-Instruct，可用 `MODEL_PATH` 指向本地权重。

```bash
python -m pip install -e .
run=examples/qwen2_5_vl_3b_geo3k_opsd.sh
teacher=Qwen/Qwen2.5-VL-7B-Instruct

# 预览最终命令，无需启动 Ray，也不会下载模型。
DRY_RUN=1 ADV_ESTIMATOR=opd TEACHER_MODEL_PATH="$teacher" bash "$run"

# 先跑两步，只输出到控制台。训练结束时默认仍会跑验证集。
ADV_ESTIMATOR=opd TEACHER_MODEL_PATH="$teacher" bash "$run" \
  trainer.max_steps=2 'trainer.logger=["console"]' trainer.experiment_name=opd_smoke
```

直接使用配置文件时，设置 `algorithm.adv_estimator=opd` 和 `worker.teacher.model.model_path`。旧配置如果只写 `opd` 而没有教师路径，会显示迁移警告并继续使用 OPSD。启动脚本会直接提示补全教师路径。

- **教师权重**只参与打分，不参与优化器更新。教师和学生可使用不同的参数规模。教师若使用 LoRA，请先合并权重。
- **输入兼容性**要求两边 token 与 ID 的映射、BOS、EOS 和 padding ID 一致。图文模型还需同一模型系列、兼容的视觉布局和预处理方式。教师上下文窗口须容纳原题和回答。当前没有跨分词器对齐。
- **显存和续训**方面，示例将教师参数卸载到 CPU，关闭额外的 KL 参考模型和自动寻找旧检查点。恢复训练时请指定相同的教师权重和 `trainer.load_checkpoint_path`。如需参考模型，传入 `algorithm.disable_kl=false algorithm.use_kl_loss=true`，并为参考模型预留资源。
- **日志**默认写入文件及 W&B。传入 `'trainer.logger=["console"]'` 可只看控制台。切换教师、数据或实验参数时请指定新的 `trainer.experiment_name`，避免覆盖之前的结果。

### 只有问题，没有标准答案

使用 `data.train_prompt_only=true` 可跳过训练奖励。准备 JSONL，每行包含一个问题，例如 `{"problem":"计算 17 乘以 23。"}`。默认每批 32 条，过滤超长样本后仍需凑够一批。可按实际字段改写 `data.prompt_key`。

```bash
ADV_ESTIMATOR=opd TEACHER_MODEL_PATH="$teacher" bash "$run" \
  data.train_files=./train.jsonl data.train_prompt_only=true data.val_files=null \
  'trainer.logger=["console"]' trainer.experiment_name=opd_unlabeled
```

`data.val_files=null` 关闭验证。也可以指定单独带标签的验证集，用任务奖励跟踪效果。无标签训练不支持按奖励筛选样本，也不会报告虚构的零奖励。

## 比较三种方式

```bash
# 默认 OPSD 需要数据集中的参考答案。
bash "$run"

# 统一采样数与参考 KL 设置，分别启动三个对照实验。
ROLLOUT_N=4 ADV_ESTIMATOR=opd TEACHER_MODEL_PATH="$teacher" bash "$run" algorithm.disable_kl=true
ROLLOUT_N=4 ADV_ESTIMATOR=opsd bash "$run" algorithm.disable_kl=true
ROLLOUT_N=4 ADV_ESTIMATOR=grpo bash "$run" algorithm.disable_kl=true
```

比较时使用相同的学生初始权重、随机种子、训练步数和验证集，并确认 OPSD 加入参考答案后没有额外过滤大量样本。可通过 `data.max_teacher_prompt_length` 调整教师提示长度。GRPO 每题至少需要两份回答。

两种蒸馏模式都在学生实际生成的 token 上计算优势。教师概率与旧学生概率均停止梯度，只有学生的策略损失参与反向传播。

```text
A_t = stop_gradient(log p_teacher(y_t | context, y_<t) - log p_old(y_t | x, y_<t))
```

- 查看 `opd/advantage_mean`、`opd/advantage_min`、`opd/advantage_max` 判断教师与学生的打分差异。自蒸馏使用 `opsd/` 前缀。
- 查看 `timing_s/teacher` 和 `timing_per_token_ms/teacher` 判断额外的打分成本。后者会计入 OPSD 的参考答案前缀。
- 有标签验证集时，用 `val/reward_score` 衡量任务表现，同时记录 `actor/grad_norm`、`perf/throughput` 和总耗时。离线正确性测试不能说明某种算法的准确率更高。

[Apache-2.0 许可证](LICENSE)
