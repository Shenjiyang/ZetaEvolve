# ZetaEvolve tasks

The [paper experiment table](../../README.md#reproducing-the-paper) lists task names, budgets, and variants. Each task directory contains a YAML configuration in `configs/`, a starting program in `initial_programs/`, and an evaluation entry point in `evaluators/evaluator_modular.py`.

For Table 3, ThirdAutoCorrIneq starts from [third_autocorr_inequality/initial_programs/initial_program.py](third_autocorr_inequality/initial_programs/initial_program.py).

## Evaluate an initial program

After [setup](../../README.md#setup), run the following from the repository root. This checks the square circle-packing evaluator without starting a model server or running search.

```bash
(cd openevolve_adapted && bash run_init_example.sh)
```

When calling an evaluator directly, pass an absolute path to the initial program. For other tasks, check the configuration filename and the evaluator entry point in the task directory. LLM-SQL and EPLB require the [dataset downloads](../../README.md#setup).

## Reading the scores

- **LLM-SQL** asks the program to reorder data for prefix reuse. The [evaluator](llm_sql/evaluators/task_evaluator/evaluator.py) checks that the row count stays the same and the total character count does not decrease. Passing those checks alone does not establish that every cell was preserved.
- **Prism** uses the reciprocal of mean KVPR over successful placements plus the fraction of successful instances. A program can score highly with low coverage. See [the evaluator](prism/evaluators/task_evaluator/evaluator.py) and Appendix F.8 of the paper.
- **Signal Processing** specifies an output length of `N - W + 1` in the [task prompt](signal_processing/configs/config_signal_processing_it_XL.yaml). The [evaluator](signal_processing/evaluators/docker_evaluator/evaluator.py) scores the returned series without cropping it. Check output length separately when inspecting a solution.

## Adding tasks

The [modular framework guide](../MODULAR_FRAMEWORK_GUIDE.md) describes the OpenEvolve interface used by [square circle packing](circle_packing_modular/). For a task with a separate evaluation environment, see the [Prism entry point](prism/evaluators/evaluator_modular.py) and its [evaluation bundle](prism/evaluators/task_evaluator/).
