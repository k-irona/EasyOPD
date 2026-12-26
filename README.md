# EasyOPD

[简体中文](README_zh.md) · [Training configuration](examples/config.yaml) · [Contributing](.github/CONTRIBUTING.md)

EasyOPD trains language and vision-language models on responses sampled by the student. It builds on [EasyR1](https://github.com/hiyouga/EasyR1) and [verl](https://github.com/volcengine/verl), sharing the rollout, policy update and checkpoint code across three experiments.

| Mode | Who scores the response? | What the scorer sees | Default responses per prompt in the example |
| --- | --- | --- | --- |
| `opd` · on-policy distillation | A separate frozen checkpoint | The student's original prompt and sampled prefix | 1 |
| `opsd` · on-policy self-distillation | The current actor under `no_grad` | The problem, a verified answer and the sampled prefix | 1 |
| `grpo` · reward baseline | The configured reward function | Completed responses and task labels | 4 |

## Check the implementation on CPU

```bash
git clone https://github.com/k-irona/EasyOPD.git
cd EasyOPD
python -m pip install -r .github/requirements-test.txt
python -m pytest -q tests --ignore=tests/test_dataset.py
```

The CPU suite creates two tiny Qwen2 models locally, loads the teacher checkpoint, checks token scores against a direct forward pass and updates the student once. GPU sharding and generation are replaced in these tests. No model weights or datasets are downloaded by the offline tests. Run `tests/test_dataset.py` separately for the Qwen2.5-VL tokenizer and Geometry3K integration.

## Run the Geometry3K example

Use a Linux CUDA environment with PyTorch, vLLM and FlashAttention for training. Install the project with `python -m pip install -e .` from the repository root. The [launcher](examples/qwen2_5_vl_3b_geo3k_opsd.sh) targets two GPUs with tensor parallelism of two. It starts with a Qwen2.5-VL-3B-Instruct student. Set `MODEL_PATH` to use a local copy.

```bash
run=examples/qwen2_5_vl_3b_geo3k_opsd.sh
teacher=Qwen/Qwen2.5-VL-7B-Instruct

# Inspect the command without starting Python, Ray or a model download.
DRY_RUN=1 ADV_ESTIMATOR=opd TEACHER_MODEL_PATH="$teacher" bash "$run"

# External OPD. Use the console for this short training run.
ADV_ESTIMATOR=opd TEACHER_MODEL_PATH="$teacher" bash "$run" \
  trainer.max_steps=2 'trainer.logger=["console"]' trainer.experiment_name=opd_smoke

# Answer-conditioned self-distillation and a reward baseline.
bash "$run"
ADV_ESTIMATOR=grpo bash "$run"
```

The full examples use file logging and W&B. Pass `'trainer.logger=["console"]'` to log locally. Update the experiment name for each new run. OPD disables automatic checkpoint discovery and the extra KL reference in this launcher. Specify `trainer.load_checkpoint_path` to resume, with the same teacher and tokenizer. Frozen teacher weights are loaded from the configured checkpoint on each launch.

### OPD with unlabeled prompts

Training examples need only the prompt field in this mode. With the example's `data.prompt_key=problem`, a line in `train.jsonl` can be `{"problem":"What is 17 times 23?"}`. Supply compatible image fields when the problem contains images. For text-only model pairs, choose a compatible student and teacher and use a text dataset.

```bash
ADV_ESTIMATOR=opd TEACHER_MODEL_PATH="$teacher" bash "$run" \
  data.train_files=./train.jsonl data.train_prompt_only=true data.val_files=null \
  'trainer.logger=["console"]' trainer.experiment_name=opd_unlabeled
```

Use enough examples for one rollout batch after filtering (32 by default). This path skips the training reward and omits reward metrics. Keep `data.val_files` pointed at a labeled validation split to evaluate independently. Reward-based online filtering requires labels.

### How the teacher is selected

- Set `algorithm.adv_estimator=opd` and `worker.teacher.model.model_path` to load a frozen Hugging Face checkpoint. The teacher has its own model config and FSDP settings. It shares the actor's device mesh, input IDs, positions, media preprocessing and scoring temperature. Use merged weights for a teacher trained with adapters.
- Student and teacher must share token-to-ID mappings and BOS, EOS and padding IDs. Multimodal models must also share the model family and compatible vision layout. There is no cross-tokenizer alignment. The teacher must cover the input context length. See [teacher validation](verl/workers/teacher.py).
- Set `algorithm.adv_estimator=opsd` to score with the actor and a verified answer from `data.answer_key`. The answer stays out of the rollout prompt. `data.max_teacher_prompt_length` sets the separate teacher budget.
- Older direct configs using `opd` without a teacher emit a migration warning and resolve to `opsd`. The Bash launcher requires an explicit teacher for `opd`.
- For an additional reference KL penalty, set `algorithm.disable_kl=false algorithm.use_kl_loss=true`. This can require a third set of weights. The KL reference remains the initial student policy. The example offloads the external teacher to CPU between FSDP passes.

## Objective and measurements

For each valid response token, both distillation modes use the sampled-token advantage

```text
A_t = stop_gradient(log p_teacher(y_t | context, y_<t) - log p_old(y_t | x, y_<t))
```

The student generates each response once. The teacher scores those exact tokens. Only the student policy loss is differentiated. The [estimator](verl/trainer/core_algos.py) ignores padded positions and rejects non-finite scores on valid tokens. Labeled rewards are useful for evaluation. GRPO uses group-normalized rewards and needs at least two responses per prompt.

| Measurement | Meaning |
| --- | --- |
| `opd/advantage_mean`, `opd/advantage_min`, `opd/advantage_max` | Teacher minus old-student log probability over valid tokens. OPSD uses the `opsd/` prefix. |
| `timing_s/teacher`, `timing_per_token_ms/teacher` | Teacher scoring time and cost per valid input token, including the OPSD answer prefix when present |
| `actor/pg_loss`, `actor/grad_norm`, `actor/kl_loss` | Update objective, gradient norm and optional reference penalty |
| `val/reward_score`, `perf/throughput` | Task score on a labeled validation split and student tokens per second per GPU |

For a controlled comparison, set `ROLLOUT_N=4`, the same `algorithm.disable_kl`, seed, student checkpoint, validation split and step budget in each run. Check how many prompts survive OPSD length filtering and compare time as well as validation scores. CPU checks establish implementation behavior only. GPU memory use and accuracy depend on the chosen checkpoints.

## Training environment and inherited tools

We provide a [Dockerfile](./Dockerfile) inherited from EasyR1 to build environments.

These commands use the EasyR1 image.

```bash
docker pull hiyouga/verl:ngc-th2.8.0-cu12.9-vllm0.11.0
docker run -it --ipc=host --gpus=all hiyouga/verl:ngc-th2.8.0-cu12.9-vllm0.11.0
```

The same image also runs under **Apptainer**.

```bash
apptainer pull easyr1.sif docker://hiyouga/verl:ngc-th2.8.0-cu12.9-vllm0.11.0
apptainer shell --nv --cleanenv --bind /mnt/your_dir:/mnt/your_dir easyr1.sif
```

Use `USE_MODELSCOPE_HUB=1` to download models from the ModelScope hub.

EasyOPD retains EasyR1's LoRA, distributed FSDP training, vLLM rollout and checkpoint merger. To export an actor checkpoint, replace the run and step names in this example.

```bash
python3 scripts/model_merger.py --local_dir checkpoints/EasyOPD/opd_smoke/global_step_2/actor
```

For distributed deployment, see the [verl multi-node guide](https://verl.readthedocs.io/en/latest/start/multinode.html). Set `trainer.nnodes` and `trainer.n_gpus_per_node` for your cluster. Launch the script once on the Ray head.

Example datasets include [math12k](https://huggingface.co/datasets/hiyouga/math12k), [Geometry3K](https://huggingface.co/datasets/hiyouga/geometry3k), [multi-image VQA](https://huggingface.co/datasets/hiyouga/journeybench-multi-image-vqa) and [mixed text and image tasks](https://huggingface.co/datasets/hiyouga/rl-mixed-dataset).

[Apache License 2.0](LICENSE)

## TODO

- Support external teacher models for OPD-style training.
- Support more VLM architectures.
- Support ulysses parallelism for VLMs.

## FAQs

> ValueError: Image features and image tokens do not match: tokens: 8192, features 9800

Increase `data.max_prompt_length` or reduce `data.max_pixels`.

> RuntimeError: CUDA Error: out of memory at /workspace/csrc/cumem_allocator.cpp:62

Reduce `worker.rollout.gpu_memory_utilization` and enable `worker.actor.offload.offload_params`.

> ValueError: No available memory for the cache blocks.

Reduce `worker.rollout.gpu_memory_utilization`, use fewer concurrent processes on the same GPU, or reduce rollout/model memory usage.

> RuntimeError: 0 active drivers ([]). There should only be one.

Uninstall `deepspeed` from the current python environment.

## Citation

EasyOPD is built on EasyR1 and veRL. Please cite and credit the upstream projects when using this repository.

```bibtex
@misc{zheng2025easyr1,
  title        = {EasyR1: An Efficient, Scalable, Multi-Modality RL Training Framework},
  author       = {Yaowei Zheng, Junting Lu, Shenzhi Wang, Zhangchi Feng, Dongdong Kuang, Yuwen Xiong, Richong Zhang},
  howpublished = {\url{https://github.com/hiyouga/EasyR1}},
  year         = {2025}
}
```

```bibtex
@article{sheng2024hybridflow,
  title   = {HybridFlow: A Flexible and Efficient RLHF Framework},
  author  = {Guangming Sheng and Chi Zhang and Zilingfeng Ye and Xibin Wu and Wang Zhang and Ru Zhang and Yanghua Peng and Haibin Lin and Chuan Wu},
  year    = {2024},
  journal = {arXiv preprint arXiv: 2409.19256}
}
```
