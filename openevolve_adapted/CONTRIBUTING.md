# Contributing to ZetaEvolve

Fork [ZetaEvolve](https://github.com/Shenjiyang/ZetaEvolve) and create a branch in your fork. Follow the [setup instructions](../README.md#setup) from the repository root. The editable installation uses the code in this directory.

## Check your change

Run these checks from the repository root.

```bash
git diff --check
bash -n run.sh
python -m compileall -q openevolve_adapted/openevolve
```

For a task change, evaluate its initial program using the [task guide](examples/README.md). Include the command, configuration, and observed score or error in your pull request. For search changes, report the budget, variant, and model used for any runs you completed.

## Review experimental changes

Explain any changes to scoring, input data, prompts, or sampling budgets. Include a small example showing how a changed verifier treats valid and invalid outputs. The model can see initial programs and evaluator source, so even comments in those files can affect an experiment.

Credit upstream work and retain applicable licenses and attribution notices. Keep model weights, downloaded datasets, run outputs, and private configuration out of the pull request.
