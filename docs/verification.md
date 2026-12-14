# Local verification

[Back to the README](../README.md) · [Synthetic results](synthetic_results.md)

| Check | Local result |
| --- | --- |
| Clean Python environments | Linux x86-64, Python 3.12.3 and 3.13.9. Package wheels installed in separate virtual environments. `pip check` passed in both. |
| Lint and formatting | `ruff check .` and `ruff format --check .` passed. |
| Test suite | 25 tests passed on each Python version. Coverage includes the time contract, malformed inputs, original and perturbed future observations, training-only thresholds, scoring, and the CLI. |
| Synthetic CLI | Full tabular runs passed on each Python version. The Python 3.12 smoke profile ran in a virtual environment without TensorFlow. |
| Optional LSTM | Both CPU ensemble members fitted and scored on the same synthetic holdout pairs in the Python 3.13 environment. |
| Notebook | All six executable cells completed in an isolated Python 3.12 kernel. The tracked copy contains source cells and clean metadata. |
| Hosted checks | The Actions workflow and Colab setup are provided for the published repository. Hosted execution is pending. |

The measured CLI wall times include package imports, training, scoring and output generation.
On the local Intel Core i5-10210U, the Python 3.12 smoke run took 6.86 s and the full tabular run
took 9.56 s. The Python 3.13 tabular run took 9.14 s and the full ensemble run took 29.94 s.
Timings depend on hardware, package versions, and process load.

The two environments used NumPy 2.5.5, pandas 2.3.3, scikit-learn 1.10.0,
LightGBM 4.7.0, and Matplotlib 3.11.2. The optional CPU run used TensorFlow CPU 2.22.0.
The core benchmark needs neither credentials nor a network service after installation.
