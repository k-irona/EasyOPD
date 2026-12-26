# Contributing to EasyOPD

EasyOPD builds on [EasyR1](https://github.com/hiyouga/EasyR1). For changes specific to this fork, target [k-irona/EasyOPD](https://github.com/k-irona/EasyOPD) on `main`. Please follow the [code of conduct](CODE_OF_CONDUCT.md).

## Reproducing a problem

Include the commit, estimator, launcher arguments, model family, tokenizer, versions of PyTorch, Transformers and vLLM, GPU layout and the first relevant traceback. For OPD, include the teacher family, offload mode and whether labels are enabled. Strip tokens, account details, private prompts and sensitive paths. A small synthetic example is often enough.

## Testing a change

Use an isolated environment and run from the repository root.

```bash
python -m pip install -r .github/requirements-test.txt
python -m pytest -q tests --ignore=tests/test_dataset.py
python -m ruff check examples scripts tests verl setup.py
python tests/check_license.py scripts tests verl setup.py
```

Bash is needed to check example arguments. The separate `python -m pytest -q tests/test_dataset.py` integration test fetches the Qwen2.5-VL tokenizer, processor and Geometry3K data on first use.

For a change to the estimator or teacher, include a deterministic CPU regression test. Keep the student rollout independent of verified answers and the teacher detached from the optimizer. Report GPU tests separately, including the exact command, rollout count, validation split and any untested configurations.

## Submitting a change

Create a branch in [your fork](https://github.com/k-irona/EasyOPD/fork). Open a pull request describing the problem, behavior change and commands you ran. Preserve existing license headers and use an Apache-2.0 SPDX header for original EasyOPD files.
