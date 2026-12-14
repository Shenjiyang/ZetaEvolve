# ZetaEvolve search implementation

This directory adapts [OpenEvolve](https://github.com/codelion/openevolve) for ZetaEvolve. The Python package retains the name `openevolve`. Install it from this checkout using the [repository setup instructions](../README.md#setup).

For paper experiments, run [the launcher](../run.sh) from the repository root. The [reproduction guide](../README.md#reproducing-the-paper) maps each experiment to its budget and search configuration.

| Component | Location |
|---|---|
| History-conditioned potential | [openevolve/frontier.py](openevolve/frontier.py) |
| Inference loop | [only_inference.py](only_inference.py) |
| Search variants | [configs/paper](configs/paper/) |
| Task prompts, initial programs and evaluators | [examples](examples/README.md) |

See [Contributing](CONTRIBUTING.md) for local checks.

## OpenEvolve attribution

The adapted code retains its [Apache 2.0 license](LICENSE). The [repository README](../README.md#citation) provides the ZetaEvolve citation.

If you use OpenEvolve in your research, please cite:

```bibtex
@software{openevolve,
  title = {OpenEvolve: an open-source evolutionary coding agent},
  author = {Asankhaya Sharma},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/codelion/openevolve}
}
```
