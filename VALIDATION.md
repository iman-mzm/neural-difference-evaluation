# Validation

Local checks used Keras with the Torch CPU backend. A TensorFlow GPU was not available in the test environment.

- Eleven unit tests passed: cipher known-answer vectors, permutations, zero-subkey inverse, balanced data and reproducibility, linear views, model gradients and complexity, metrics, execution schedule, reference roles, manifest guard and paired-test data checks.
- Small SPECK and GIFT end-to-end runs without controls completed, including report and figure generation.
- Small SPECK run with all controls completed, including ranking, held-out evaluation and architecture controls.
- Small GIFT run with all controls reached the held-out evaluator but exceeded the execution limit; full completion was not verified. All GIFT model variants passed the gradient and complexity tests.
- The independent confirmation, extended training and top-two functions completed a reduced-pool SPECK test with real small fits and generated their reports. This used shortened budgets and, for confirmation, one seed.
- Report generation was also checked using previously completed full-budget result archives in a temporary directory. This is a report check, not a new training run.
- The complete command schedule was checked without launching full-budget training. The GPU smoke test and full-budget fresh runs are still required.

The cipher, data and model modules retain the tested implementations. The default search uses two presentations per training window. Accuracy and statistical conclusions must come from actual runs. The one-pass and two-pass protocols must be distinguished in reporting.
