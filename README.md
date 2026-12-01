# Neural Difference Evaluation

Conditional input-difference evaluation and lightweight cipher-aligned neural distinguishers for differential cryptanalysis of SPECK32/64 and GIFT-64.

The framework uses a shared conditional network to rank candidate input differences and trains a dedicated distinguisher on the selected difference. The distinguisher combines raw ciphertext pairs with deterministic public linear views and relation mixing derived from the cipher structure. The experiments assess difference selection, distinguishing accuracy and computational cost under a common training protocol.

## Experimental scope

| Setting | SPECK32/64 | GIFT-64 |
| --- | ---: | ---: |
| Rounds | 5–9 | 4–9 |
| Candidate input differences | 528 | 2160 |
| Main distinguisher | Fused-Aligned | Fused-Aligned |

The default search uses two presentations of each training window, followed by refinement of 64 candidates, independent confirmation of eight finalists and selection of the highest-scoring difference. Each specialist is trained on 10 million pairs and evaluated using separate validation and test sets of one million pairs each. The main training budget is ten epochs with three independent seeds.

The experiments include Gohr-style residual baselines, controls with matched input representations and approximate parameter counts, architecture and evaluator ablations, independent difference-selection confirmation, a top-two selection control and a targeted 50-epoch training study. Published results are kept separate from local comparisons.

## Requirements

- Linux with Python and a working TensorFlow GPU environment.
- A C compiler (`cc`) for the cipher implementation.
- Python packages listed in `requirements.txt`.

With an existing compatible TensorFlow environment activated, install any missing dependencies if needed:

```sh
python -m pip install -r requirements.txt
```

No downloaded datasets are required. All training and evaluation pairs are generated locally. Once the environment is installed, the experiments can run offline.
The reported experiments were conducted on an NVIDIA GeForce RTX 5090 using Python 3.12.14, TensorFlow 2.21.0, and Keras 3.15.1, with mixed float16 precision and JIT compilation disabled.

## Quick start

Check the source and cipher implementation:

```sh
python -m nd.ciphers
python run.py check
python -m unittest discover -s tests -v
```

Run a reduced-budget execution check:

```sh
python run.py smoke --no-ablations --out smoke
```

The smoke run checks the pipeline; its accuracy is not a research result.

## Reproducing the experiments

```sh
python run.py all --out results_reproduction
```

This runs the main experiments, independent confirmation, extended training and top-two control, and generates the summaries and figures. Each main round is executed in a separate process. Full runs require substantial GPU time and disk space.

An interrupted run can be resumed by repeating the same command. Completed tasks are reused; incomplete training tasks restart. Do not mix output directories belonging to different code or settings.

To regenerate reports and collect the results:

```sh
python run.py report --out results_reproduction
python collect_results.py results_reproduction --output results_reproduction.zip
```

The report directory `results_reproduction/summary/` contains CSV tables, statistical summaries and figures in PDF, SVG and PNG formats. Detailed histories, predictions and checkpoints are stored in the experiment directories. Add `--predictions` or `--weights` to the collection command when those files are needed.

## Repository layout

| Path | Purpose |
| --- | --- |
| `run.py` | Experiment entry point |
| `nd/cipher.c`, `nd/ciphers.py` | Cipher implementations and known-answer tests |
| `nd/data.py` | Data generation and candidate differences |
| `nd/models.py` | Evaluator, distinguishers and control architectures |
| `nd/train.py` | Training, scoring and evaluation |
| `nd/experiments.py` | Independent confirmation and additional controls |
| `nd/report.py`, `nd/figures.py` | Statistical summaries and figures |
| `tests/` | Implementation and pipeline tests |
| `references.csv` | Selected published comparison results |
| `collect_results.py` | Result collection |

## Protocol and interpretation

See [Experimental protocol](EXPERIMENTS.md) for the exact data budgets, seed assignments, search stages, baselines, ablation settings, staged commands and statistical conventions.

The search is restricted to its defined candidate pool and does not guarantee global optimality. Comparisons with published accuracies are contextual when training schedules or input encodings differ. Results across seeds, validation-selected runs and best observed test accuracies are reported separately. Weak or absent distinguishing signals in the tested higher rounds do not establish cipher security.

## Experimental Results

The experimental results supporting the paper are available in the following locations:

- [Aggregated results, statistical analyses, ablation studies, and figures](results_fresh/summary/)
- [Experimental configuration and source-code hashes](results_fresh/manifest.json)
- [Complete detailed experimental results](../../releases)

The released archive contains numerical results, training histories, candidate rankings, statistical summaries, and generated figures. Model weights and raw prediction arrays are not included. The reported paired statistical results are available in `paired_tests.csv`; independent recomputation of these tests requires the corresponding prediction arrays or reproduction of the experiments.
