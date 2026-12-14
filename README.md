# ZetaEvolve: History-Conditioned Potential Value for Self-Evolving Search

Code for the NeurIPS 2026 paper. ZetaEvolve searches over programs with a frozen LLM. Each node in the search tree has an observable history, and ZetaEvolve selects nodes to expand by a history-conditioned potential value. Model weights are never updated.

\[
\hat V(h^u)=r(u)\,\rho^{\frac{n_u+c_u}{D}}+\beta\,\Delta_{\max}(u)\,\rho^{\frac{2n_u}{D}},\qquad D=\ln(e+kN)
\]

The potential is implemented in `openevolve_adapted/openevolve/frontier.py` (`compute_zetaevolve_scores`).

## Setup

Use Linux (or WSL2) and Python 3.12. Local serving additionally requires an NVIDIA GPU and a CUDA/driver combination supported by your SGLang installation. API runs do not require a local GPU or SGLang.

```bash
git clone https://github.com/Shenjiyang/ZetaEvolve.git
cd ZetaEvolve
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e openevolve_adapted
python -m pip install -r requirements-inference.txt
python -m pip install sglang        # local-model runs only
```

Download the desired model weights separately and set `HF_CHECKPOINT` to their local directory. The server context must fit the input prompt plus the requested output length.

Before running LLM-SQL, download its datasets:

```bash
bash openevolve_adapted/examples/llm_sql/evaluators/task_evaluator/download_dataset.sh
```

EPLB also needs the workload file. Download it before starting an EPLB run:

```bash
bash openevolve_adapted/examples/eplb/evaluators/task_evaluator/download_workload.sh
```

The task evaluators with `task_evaluator/requirements.txt` (or `docker_evaluator/requirements.txt`) create their own cached virtual environments on first use, so the first evaluation needs network access. API endpoints, credentials, and local model weights are supplied by the user.

## Default configuration

`bash run.sh` runs the paper's main setting. It starts an SGLang server for `HF_CHECKPOINT`, then runs the search with `openevolve_adapted/configs/paper/zetaevolve.yaml`:

| Setting | Value |
|---|---|
| \(\beta\), \(\rho\), \(k\) | 1.5, 0.96, 0.1 |
| children kept per parent \(K\) | 2 |
| prompt history \(L\) | 1 (selected node plus its immediate parent) |
| sibling blocking | on |
| parents per step \(B\), children per parent \(M\) | 32, 16 (512 rollouts per step) |
| steps | 60 |

```bash
HF_CHECKPOINT=/path/to/DeepSeek-R1-0528-Qwen3-8B TASK=third_autocorr_inequality bash run.sh
```

The paper ran the local experiments on two H100s with batched sampling through Slime. This release calls SGLang directly; the sampled rollouts per step are the same. For two GPUs, set `TP=2` or `EXTRA_SGLANG_ARGS="--dp-size 2"`.

The implementation uses the following engineering conventions:

- The initial database contains one root. The first local batch reuses that root for the requested rollout slots and retains the initial children to seed the parent pool. Top-2 filtering applies to subsequent expansions.
- Both ZetaEvolve and PUCT use sibling blocking when it can fill the whole batch. Otherwise, that batch falls back to its unrestricted ranking. If the database itself has fewer than \(B\) nodes, remaining prompt slots use the existing database sampler.
- ZetaEvolve's parent-reuse counter is reset to 1 after a new best direct child. Counts 0 and 1 both have zero effective penalty through \(\max(0,n^{\rm raw}-1)\); the next non-improving expansion reaches 2 and starts decay.

The database capacity is 10,000 programs. `ablate_no_topk` removes per-parent Top-2 filtering but keeps this global capacity; when it is reached, the existing database eviction policy still applies.

## Reproducing the paper

Run all experiments from the repository root with `run.sh`. With no arguments it uses the local defaults above and accepts environment overrides. Specify a budget to use the corresponding sampling settings and save the selected search configuration. Local budgets use SGLang. The API budget connects directly to the configured endpoint.

```bash
bash run.sh <budget> [variant]
```

`budget` is `local-8b` (DeepSeek-R1-0528-Qwen3-8B, 32×16, 60 steps), `local-1.5b` (ProRL-1.5B-v2, 32×16, 100 steps), or `api` (one node and one sample per step, 100 steps). `variant` is a file in `openevolve_adapted/configs/paper/`; the default is `zetaevolve`. The paper reports averages over three independent runs. With an explicit budget, the effective search config is saved as `search_config.yaml` in its output directory.

`zetaevolve` is the main setting. Each other file changes one thing and leaves the rest identical. Inside the yaml, `search_method: zetaevolve_frontier` is the code name of the paper potential, and `puct_frontier` is the PUCT selector.

| Variant | The one change, relative to `zetaevolve` |
|---|---|
| `zetaevolve` | none. \(\beta=1.5\), \(\rho=0.96\), \(k=0.1\), \(K=2\), \(L=1\), sibling blocking on |
| `ablate_no_topk` | disable per-parent Top-2 filtering (`top_k_per_parent: 0`). Paper row: w/o Top-2 DB |
| `ablate_no_history` | \(L=0\), selected node only. Paper row: w/o History Trajectory Prompt |
| `ablate_no_sibling_block` | sibling blocking off |
| `ablate_no_current_decay` | no decay on the \(r(u)\) term |
| `ablate_no_delta` | drop the \(\Delta_{\max}\) term |
| `ablate_no_stagnation` | the \(r(u)\) term decays with \(n_u\) only, no \(c_u\) |
| `ablate_puct_decay` | replace \(\rho^{x/D}\) with \(1/(1+x)\) on both terms |
| `puct` | select by vanilla PUCT instead of the potential. Same \(K\), \(L\), sibling blocking, and budget |
| `puct_qdecay` | PUCT, with the \(Q\) term decayed by \(\rho^{2 n_u / D}\) |
| `puct_pstag` | PUCT, with the exploration term decayed by \(\rho^{c_u / D}\) |

Sweeps of \(\rho\), \(k\), and \(L\) do not have their own files. `RHO` overrides both \(\rho\) fields, `K` overrides the formula's \(k\) (`search_decay_k`, not the number of children kept), and `L` overrides `prompt_history_window`. The script copies the chosen variant and applies the override.

| Paper | Budget | Variant / overrides | Tasks |
|---|---|---|---|
| Tables 1–2 (math, ADRS) | `local-8b` | `zetaevolve` | `heilbronn_triangle`, `heilbronn_convex_13`, `minmax_distance_3d14`, `signal_processing`, `eplb`, `prism`, `llm_sql`, `txn_scheduling` |
| Table 3, ZetaEvolve | `local-8b` | `zetaevolve` | `circle_packing_modular`, `hadamard_matrix`, `third_autocorr_inequality` |
| Table 3, Zeta⁻+PUCT | `local-8b` | `puct` | same |
| Ablation | `local-8b` | `ablate_no_topk`, `ablate_no_history`, `ablate_no_sibling_block` | `third_autocorr_inequality` |
| Grid search (\(k\), \(\rho\)) | `local-1.5b` | `RHO` ∈ {0.90, 0.92, 0.94, 0.96, 0.98}, `K` ∈ {0.10, 0.25, 0.50} | `third_autocorr_inequality` |
| Grid search on Circle Packing | `api`, DeepSeek-V4-Flash | `RHO` ∈ {0.90, 0.94, 0.96}, `K` ∈ {0.1, 0.5} | `circle_packing_modular` |
| Transfer to API models | `api`, DeepSeek-V3 | `zetaevolve` | `circle_packing_modular`, `circle_packing_rect`, `heilbronn_triangle`, `heilbronn_convex_13`, `minmax_distance_3d14` |
| Matched ADRS comparison | `api`, DeepSeek-V4-Flash and Qwen3-Coder-Next | `zetaevolve` | `eplb`, `prism` |
| Potential ablation | `api`, DeepSeek | `ablate_no_current_decay`, `ablate_no_delta`, `ablate_no_stagnation`, `ablate_puct_decay` | `circle_packing_modular` |
| Controls against simpler PUCT | `api`, DeepSeek-V4-Flash | `puct`, `puct_qdecay`, `puct_pstag` | `circle_packing_modular` |
| Textual history length | `api`, DeepSeek-V4-Flash | `L` ∈ {0, 1, 2, 3} | `heilbronn_triangle` |

For Table 3, `puct` runs Zeta⁻+PUCT. It retains the ZetaEvolve search loop and changes the node selection rule. The ThetaEvolve scores in Table 3 come from [ThetaEvolve](https://arxiv.org/abs/2511.23473) (paper Appendix A.2). The launcher covers the two ZetaEvolve rows.

Examples:

```bash
# Ablation without Top-2 database filtering
HF_CHECKPOINT=/path/to/DeepSeek-R1-0528-Qwen3-8B TASK=third_autocorr_inequality \
  bash run.sh local-8b ablate_no_topk

# One grid cell
HF_CHECKPOINT=/path/to/ProRL-1.5B-v2 TASK=third_autocorr_inequality RHO=0.94 K=0.25 \
  bash run.sh local-1.5b

# API run
OPENAI_API_KEY=... OPENAI_API_BASE=https://api.deepseek.com/v1 OPENAI_API_MODEL='your-model-id' \
  TASK=circle_packing_rect bash run.sh api
```

Appendix A.2 describes which baseline results were cited and which experiments were rerun.

## Run records and resuming

With an explicit budget, default output paths separate the budget, model/backend identity, task, variant, and seed. API runs with different model names or endpoints therefore have different directories. You can set `SAVE_DIR` explicitly; the runner checks the saved model, configuration, sampling settings, and source fingerprints before resuming.

Without a budget argument, local runs use `save/sglang/` and read the search configuration from `EXP_CONFIG` or the default YAML.

Run records include the following files.

- `search_config.yaml`: the chosen paper variant and grid overrides (explicit budgets only).
- `run_config.json`: the effective search, prompt, evaluator, model, sampling, and seed settings. API credentials are omitted.
- `environment.json`: Python, installed package versions, GPU/driver information, Git revision, and local server settings for each session. These are records of the environment actually used, not a claim that an untested package combination reproduces the paper.
- `run_status.json`: running, completed, or failed, with the number of completed iterations.
- `program_database/`: programs, search history counters, and the Python random state, saved after every completed iteration. `--save-interval` controls the additional result snapshots.

Use the same command and output directory to resume a new-format snapshot. A snapshot created before search-state recording cannot provide an exact continuation and is rejected. Model-side randomness and different GPU/software stacks can still prevent bitwise identical generations.

The defaults are `ROLLOUT_TEMPERATURE=1.0`, `ROLLOUT_TOP_P=1.0`, and `ROLLOUT_MAX_RESPONSE_LEN=16384`. `ALIGN_ADA_CONTEXT=0` disables the evaluator-source/technique guidance context, which is enabled by default. Local server options are set through `TP` and `EXTRA_SGLANG_ARGS`.

Budgets count rollout slots, including invalid programs and evaluation timeouts. They are not refilled until a target number of valid solutions is reached. As in ThetaEvolve's HTTP client, a failed HTTP request is retried within its existing slot (up to 60 attempts); exhausted retries stop the run with an error. An API run completing 100 slots does not mean that 100 programs passed the verifier. Infrastructure failures are reported as failed runs rather than normal completions.

## Tasks

Task definitions, evaluators, and initial programs are in `openevolve_adapted/examples/`. Paper names map to task directories as follows: CirclePacking (Square) `circle_packing_modular`, CirclePacking (Rect) `circle_packing_rect`, ThirdAutoCorrIneq `third_autocorr_inequality`, HadamardMatrix `hadamard_matrix`, Heilbronn (Triangles) `heilbronn_triangle`, Heilbronn (Convex) `heilbronn_convex_13`, MinMax Distance `minmax_distance_3d14`, Signal Processing `signal_processing`, EPLB `eplb`, Prism `prism`, LLM-SQL `llm_sql`, TXN `txn_scheduling`.

## Acknowledgements

The search loop builds on [OpenEvolve](https://github.com/codelion/openevolve) (`openevolve_adapted/`, Apache-2.0).

The parallel sampling and HTTP client draw on [ThetaEvolve](https://arxiv.org/abs/2511.23473). Several tasks adapt evaluators and initial programs from [SkyDiscover](https://github.com/skydiscover-ai/skydiscover/tree/0d932b690670a7e544388ad362e9876c8bd256a0/benchmarks) ([framework paper](https://doi.org/10.1145/3786335.3813221)). The optional evaluator context and technique guidance follow [AdaEvolve](https://arxiv.org/abs/2602.20133).

See the [task guide](openevolve_adapted/examples/README.md) for evaluator details and [contributing guide](openevolve_adapted/CONTRIBUTING.md) for development checks.

## Citation

If you use ZetaEvolve in your research, please cite the paper.

```bibtex
@inproceedings{shen2026zetaevolve,
  title = {{ZetaEvolve}: History-Conditioned Potential Value for Self-Evolving Search},
  author = {Shen, Jiyang and Zhang, Xiaojing and Lyu, Bochen and Zhu, Zhanxing},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2026}
}
```
