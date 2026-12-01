# Experimental protocol

Conditional input-difference evaluation and cipher-aligned lightweight neural distinguishers for SPECK32/64 and GIFT-64.

## Running the experiments

Use the existing TensorFlow GPU environment on Linux. A C compiler (`cc`) is required; the cipher library is built locally. The Python dependencies are listed in `requirements.txt`. No network access or downloaded data are required once the environment is installed.

```sh
python -m nd.ciphers
python run.py check
python -m unittest discover -s tests -v
python run.py smoke --out smoke --no-ablations
python run.py all --out results_reproduction
python collect_results.py results_reproduction --output results_reproduction.zip
```

The smoke profile is an execution check, not an accuracy experiment. For a smoke run with controls, omit `--no-ablations` and use another output directory. Use `all` for the complete experiment. It runs each round in a fresh process and then runs independent difference confirmation, extended training and the top-two selection control. It regenerates the reports at the end. Full runs require considerable GPU time and disk space.

For a staged run with the same settings:

```sh
python run.py run --cipher speck --rounds 5,6,7,8,9 --out results_reproduction
python run.py run --cipher gift --rounds 4,5,6,7,8,9 --out results_reproduction
python run.py confirmation --out results_reproduction
python run.py budget --epochs 50 --out results_reproduction
python run.py shortlist --out results_reproduction
python run.py report --out results_reproduction
```

Default coverage is SPECK 5–9 and GIFT 4–9. Do not mix output directories from different code or configurations. Completed tasks are reused; an incomplete fit restarts. After an interruption, rerun the same command. A manifest records source hashes, environment, precision, seeds and budgets. `report` may be run on a completed subset. Only one training command should write to a given directory at a time.

The default evaluator uses two training passes per generated window. To run the one-pass protocol as the main comparison, use `--passes 1` consistently with a separate directory, for example `python run.py all --passes 1 --out results_single`. The one-pass and two-pass data must not be pooled as identical methods. The full independent confirmation always examines both passes.

The extended-budget default is 50 epochs on SPECK-6 and GIFT-5, seed 11001, with fixed comparison differences. It is a sensitivity experiment, not a multi-seed estimate. To plan an extended-budget experiment with all three main seeds, use `--budget-seeds 11001,11002,11003` on the first `budget` invocation (or pass it to `all`). `--epochs 20` and `--epochs 100` are supported in separate budget subdirectories. The original ten-epoch protocol is unchanged. `--budget-cases speck:5,speck:6,gift:5` selects other fixed-reference cases with available baseline fits; changing a saved budget plan requires a separate output directory.

## Data and training

Each sample contains one ciphertext pair. Positive examples have the specified XOR plaintext difference; negatives use independently sampled plaintexts. A fresh random key is shared within each pair. Training, validation and test draws use distinct seeds. Same-cipher, round, difference and seed comparisons use identical draws. The test-stream hash is stored with each specialist result.

The specialist uses 10,000,000 training, 1,000,000 validation and 1,000,000 test samples, ten epochs, Adam, MSE, batch 4096, and the checkpoint with minimum validation loss. The learning rate cycles from 0.001 to 0.0001 over ten epochs. Gohr controls retain L2 regularization and use the common budget rather than the original staged schedules. Three specialist seeds (11001–11003) and three evaluator seeds (12001–12003) are paired in order. The inference decision is probability >= 0.5; Keras epoch accuracy uses its own binary accuracy convention. The independently recomputed validation and test metrics use the inference decision.

The main specialist is `fused_aligned`. Inputs are raw ciphertext pairs; XOR and public linear views are computed internally. The 16 positions correspond to bit indices of the two SPECK words or the GIFT nibbles, with LSB-first ordering. SPECK uses the public rotation of the XOR of its output words; GIFT uses the inverse bit permutation. The graph for relation mixing is derived from the cipher. No unknown key information is supplied.

The conditional evaluator searches 528 SPECK and 2160 GIFT differences (weight one or two, plus all single-active-nibble differences for GIFT). Screening uses 4096 training and 4096 scoring pairs per candidate. Refinement of the best 64 uses 32768 fresh training and scoring pairs each. The top eight receive a further 65536 scoring pairs each. Finalist scores combine both scoring stages by sample count. The score is 1 - 4 MSE. Each training window is presented twice by default, with separate shuffling but no additional unique examples. These are two presentations of each window, not two full passes over a stored global dataset. Scoring uses separate data streams. Stage-dependent scores are not globally calibrated.

Bias and DDC use the same candidate set and screen/refine scoring sizes, but positive pairs only. They are fixed-budget statistical controls, not complete reconstructions of other search algorithms. Their measured costs and different data budgets are recorded. The reference set is evaluated independently and is not inserted into the blind search. Best reference and panel entries are selected by validation accuracy. References are not guaranteed global optima. The high-weight GIFT difference is outside the blind candidate pool.

## Controls

- Gohr-D1/D10 with raw pairs and, at SPECK 5–7 and GIFT 4–7, the same public linear and XOR views as the main model. The latter separates architecture from input representation.
- Local and randomly relabelled relation graphs, no linear view, duplicate-input width control, separated fusion, parameter-matched Gohr, separable Gohr and a DBitNet-style control. Local/random graph and duplicate-view controls retain the main model's parameter and MAC counts. The random graph uses a fixed relabelling rather than independent random edges.
- Zero-subkey inverse difference is an additional feature control. It is not a true previous-round difference in general.
- Evaluator controls at five rounds: one/two passes, no conditioning, no confirmation, quarter exposure, held-out differences and a small independent evaluator panel. Reduced-budget specialist labels (500k/100k/100k, four epochs) are used for ranking panels, not full-budget outcomes.
- Independent confirmation: SPECK 5–6 and GIFT 4–6, evaluator seeds 14001–14003 and specialist seeds 13001–13003. Both pass settings use the same specialist budget. Comparisons include fixed literal references and the panel reference selected using main-run validation data. For GIFT-4, `0xe0000` is a local fixed control; `0xa` is also checked as a published literal reference. Other published comparisons remain contextual until cross-implementation bit conventions are checked.
- Top-two control: SPECK-6, evaluator seeds 15001–15003 and specialist seeds 16001–16003. Selection is based on validation accuracy. The reference is not added to the two candidates; it is trained separately if absent. This is not the default selection policy.
- Extended training: fixed-reference SPECK-6 and GIFT-5, with the main model, Gohr-D10 and Gohr-D10 using the same input views. All three use the same long budget and data. The ten-epoch difference comparisons do not establish the ordering at 50 or 100 epochs.

`references.csv` records selected published results separately from local experiments. `summary/reference_context.csv` joins them with local fits on the same literal differences. These are contextual comparisons, not identical-protocol replications. The ISRN representation, training settings and encoding are not reproduced. A known-answer test validates the local cipher, not another implementation's feature encoding. The separable Gohr control is not a MobileNet reconstruction; DBitNet is adapted to the common protocol.

## Analysis and interpretation

Seed-level t intervals describe variability across training runs; paired McNemar tests describe predictions conditional on trained models and matched test pairs. These are separate quantities. Noninferiority uses a 0.2 percentage-point margin. A failure to establish noninferiority is not equivalence. Intervals across multiple reference comparisons are exploratory and are not adjusted for multiplicity. Three seeds give limited precision. Exact reference recovery and a positive test difference are recorded separately; an observed positive difference is not automatically statistically established superiority.

`model_summary.csv` retains the mean, standard deviation, interval, validation-selected test result and best observed test result separately. Do not substitute the best observed run for the mean. The selection stage never chooses a candidate using its test accuracy.

The target is reference recovery or better distinguishing performance in the lower, stronger-signal rounds. Higher-round failures are reported. `chance_tests.csv` reports within-round Bonferroni-adjusted tests above chance and simultaneous Wilson intervals within [49.8%, 50.2%] separately. The binomial null is a working reference for balanced data. No significant signal is not proof of absence. Review AUC as well as accuracy. If the tail retains evidence of signal, extend the round range explicitly. A small ranking panel is not an exhaustive specialist ranking.

MACs count convolution, dense and weighted relation mixing; feature operations, normalization and memory movement are excluded. Training, inference and data generation times are recorded separately. End-to-end cost includes search and specialist generation/training; a separate field includes test generation and inference. Statistical search times are standalone measurements reused across specialist trials. `search_efficiency.csv` contrasts actual pair and presentation counts with an estimated exhaustive full-budget specialist count. It does not claim measured exhaustive runtime.

## Output files

`summary/` contains the full run table, model and reference summaries, paired tests, feature controls, end-to-end costs, search efficiency, screening and chance tests, evaluator controls and ranking panels, independent confirmation and extended-training results. `claim_checks.json` records coverage and flags for further review. The detailed per-task histories, weights, predictions and rankings are retained in their experiment directories.

The following figures are generated in PDF, SVG and 300-dpi PNG: `architecture`, `round_accuracy`, `fixed_reference_accuracy`, `evaluator_comparison`, `ranking`, `accuracy_cost`, `selection_margin` and per-case extended learning curves. All numerical plots use saved experiment records. No historical training results are copied into a new run.

`collect_results.py` collects CSV, JSON, TXT and figures. Add `--predictions` to retain test outputs for independent paired-test verification and `--weights` to retain checkpoints. These options can substantially increase archive size. Report regeneration without predictions can reconstruct seed-level summaries but cannot recompute paired tests. Keep the original result directory locally.
