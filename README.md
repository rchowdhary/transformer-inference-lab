# Transformer Inference Performance Lab

An independent personal portfolio project developed by Ravi Chowdhary with substantial ChatGPT assistance. This educational engineering project explores selected components of transformer inference, model export, validation, and performance measurement.

This focused first edition is intentionally smaller than the original private research and engineering repository. It contains selected Python implementations and tests, rather than the complete historical experiment pipeline.

## Engineering scope

- Benchmark input construction and timing/statistical measurement.
- PyTorch baseline model loading with offline-first safeguards.
- ONNX export and structural validation for the selected classifier contract.
- Bounded TensorRT environment diagnostic interfaces.
- Automated tests for these components and publication safeguards.

TensorRT diagnostic interfaces are not evidence of successful GPU inference, TensorRT engine execution, or real native process cleanup.

## Architecture and methodology

The selected modules are composable building blocks rather than an end-to-end historical experiment runner.

| Component | Responsibility |
| --- | --- |
| `benchmark_inputs.py` | Construct synthetic benchmark inputs. |
| `benchmark_timing.py` | Measure CPU inference timing and summarize latency and throughput. |
| `pytorch_baseline.py` | Load a caller-reviewed classifier/tokenizer and perform text prediction. |
| `onnx_export.py` | Export the classifier to a caller-approved private destination. |
| `onnx_validation.py` | Inspect and validate the selected ONNX graph contract. |
| `tensorrt_environment.py` | Provide separate, bounded environment diagnostics, with native tool execution opt-in. |

The timing tests exercise warm-up and measured iterations, inference mode, input validation and statistics. The export/validation path checks a classifier graph with two INT64 inputs (`input_ids`, `attention_mask`), dynamic batch and sequence dimensions, and float logits of shape `[batch, 2]` (default opset 18). Structural graph checks and a small synthetic CPU comparison are distinct from full numerical-equivalence or performance studies. GPU environment diagnostics do not constitute an inference backend.

## Layout

- `src/inference_lab/`: selected implementation modules and package initializer.
- `tests/`: six selected test modules.
- `requirements-dev.txt`: recorded dependency versions for the scoped verification environment.
- `pyproject.toml`: local test discovery configuration.
- `RELEASE_NOTES.md`: scope, verification evidence, and limitations.

## Verification environment and local use

The engineering preparation baseline and the exact assembled edition were verified on Windows with Python 3.11.15 using CPU-based tests. The assembled-edition run matched all eleven recorded dependency versions, checked the active installed dependency metadata (43 distributions and 57 active requirement edges, no discrepancies), and confirmed ONNX Runtime CPUExecutionProvider availability. The recorded dependency versions are listed in `requirements-dev.txt`. This list is not a complete transitive lockfile or a claim that a fresh installation has been verified on another machine.

Use an already provisioned Python environment containing the required packages. From a private working copy, with no sensitive credentials in the test environment, the following is an illustrative ordinary local CPU test invocation from the repository root. It has not been verified as a literal invocation and does not reproduce the controlled verification harness. On PowerShell:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
python -m pytest tests
```

These environment variables are not a security sandbox. Use an offline or otherwise appropriately isolated environment if network denial is required. The accepted assembled-edition verification used an exact private working copy, the shipped `pyproject.toml`, a reviewed `pytest.main()` wrapper, isolated Python startup, private caches/temporary directories, a restricted inherited environment, and Python-level audit controls. This does not establish ordinary Python startup equivalence, fresh installation, cross-platform compatibility, or operating-system-level containment. No model or dataset download is required by the accepted synthetic CPU test scope.

## Resource and output policy

Model loading via `load_tokenizer` and `load_model` is offline-first (`allow_download=False`). The default identifier in the code is `distilbert-base-uncased-finetuned-sst-2-english`; it is a reference, not a bundled or verified historical model revision. Any optional retrieval must be explicitly authorized, use an explicit pinned revision, avoid implicit authentication and remote code, and respect the upstream model's terms. For an explicitly reviewed local model directory or cache, use the default offline policy. Optional retrieval is outside the offline test procedure and requires `allow_download=True` and a full 40-character commit hash; use the same reviewed revision for model and tokenizer. The caller must establish resource trust and applicable rights. Model weights are loaded with `use_safetensors=True`; this is not a guarantee of resource authenticity or safety. No historical model revision is inferred or asserted here.

Do not supply credentials or private paths in public output. `inspect_tensorrt_environment()` does not search ambient PATH or launch diagnostic tools by default. To opt in, supply operator-reviewed absolute directories via `trusted_bin_dirs`. Returned environment metadata still requires privacy review; bounded subprocess capture is not a sandbox or process-tree containment guarantee. `export_sequence_classifier_to_onnx` requires a caller-approved existing `output_root`; use a private generated-artifact directory on a filesystem supporting hard links. Do not target the source repository. Structural checks are not numerical equivalence verification. The selected export design rejects overwrite and external ONNX data; it is not a claim of race-proof filesystem security. No model weights, datasets, provider API data, or raw private verification reports are bundled.

## Evidence and limitations

Two separate controlled Windows CPU verification stages on December 5, 2026 established the following scoped results:

| Verification population | Result |
| --- | --- |
| Selected engineering preparation baseline | 70/70 passed |
| Exact assembled edition (before subsequent documentation-only revisions) | 70/70 passed in 23.04 s |

The assembled-edition run used the same 70 unique expected cases with zero failures, errors, skips, xfails, xpasses or deselections, and successful console/JUnit reconciliation. The first assembled-edition attempt stopped at collection on three unexpected blocked bootstrap probes; a reviewed classifier correction (not a change to the candidate or installed dependencies) enabled the successful run. Four known bootstrap probes remained blocked, with zero unexpected denials reported. The preservation checks passed. The test duration is not a model-inference performance metric.

The scoped tests include a miniature synthetic local BERT model/tokenizer roundtrip and a tiny classifier comparison between PyTorch and ONNX Runtime CPU on two input shapes. These results do not reproduce historical benchmarks, establish real GPU performance, verify live model retrieval, or represent the full original repository test suite. The historical 362 reported tests are a separate population. Fresh installation and literal ordinary invocation remain unverified.

Historical experimental visualizations are available separately in the [Transformer Inference Performance Explorer](https://huggingface.co/spaces/rchowdhary/transformer-inference-performance-explorer). The Explorer is not a substitute for the code and does not establish reproduction by this edition.

## Authorship and third-party references

Developed as an independent personal educational portfolio project by Ravi Chowdhary with substantial ChatGPT assistance. This disclosure is not a claim of exclusive copyright or independent human authorship of every line.

The implementation and tests reference Python, PyTorch, Hugging Face Transformers, ONNX, ONNX Runtime, Protocol Buffers, NumPy, pytest, safetensors, packaging, Hugging Face Hub and Tokenizers. See `requirements-dev.txt` for the recorded versions. These libraries are not redistributed here. Consult their upstream license and notice information for any separate installation or redistribution.


### Recorded software references

The following release-specific upstream declarations identify referenced dependencies, not a license grant for this project or an audit of every bundled component of upstream wheels. No dependency source, binary, or notice file is copied into this edition. If separately redistributing any dependency, consult and retain the applicable upstream license and notices.

| Package | Recorded version | Upstream declared license |
| --- | --- | --- |
| [torch](https://pypi.org/project/torch/2.5.1/) | 2.5.1 | BSD-3-Clause |
| [transformers](https://pypi.org/project/transformers/5.17.0/) | 5.17.0 | Apache-2.0 |
| [onnx](https://pypi.org/project/onnx/1.17.0/) | 1.17.0 | Apache-2.0 |
| [onnxruntime](https://pypi.org/project/onnxruntime/1.20.1/) | 1.20.1 | MIT |
| [protobuf](https://pypi.org/project/protobuf/4.25.5/) | 4.25.5 | BSD-3-Clause |
| [pytest](https://pypi.org/project/pytest/9.1.1/) | 9.1.1 | MIT |
| [numpy](https://pypi.org/project/numpy/2.0.1/) | 2.0.1 | BSD family |
| [safetensors](https://pypi.org/project/safetensors/0.8.0/) | 0.8.0 | Apache Software License |
| [packaging](https://pypi.org/project/packaging/26.0/) | 26.0 | Apache-2.0 OR BSD-2-Clause |
| [huggingface-hub](https://pypi.org/project/huggingface-hub/1.33.0/) | 1.33.0 | Apache-2.0 |
| [tokenizers](https://pypi.org/project/tokenizers/0.23.2/) | 0.23.2 | Apache-2.0 |

The default DistilBERT model identifier refers to a model fine-tuned on SST-2. For background, see Sanh et al., *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter* (2019), [arXiv:1910.01108](https://arxiv.org/abs/1910.01108). See the [upstream model card](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) (Apache-2.0 declaration, not evidence of the historical revision), and for dataset context see Socher et al., [Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank](https://aclanthology.org/D13-1170/) (2013), and Wang et al., [GLUE](https://arxiv.org/abs/1804.07461) (2018). Model, tokenizer and dataset rights are separate from the code; no model, dataset or weights are distributed, and no historical commit revision is asserted.

NVIDIA TensorRT and NVIDIA GPU diagnostic tools are separately supplied resources subject to their own terms; no SDK, container, engine or executable is bundled. The project is not affiliated with or endorsed by the upstream providers.

Referenced third-party materials retain their applicable rights and terms. Public availability does not itself confer unrestricted reuse; no additional blanket open-source or open-data license is granted by this edition. Applicable platform terms and third-party permissions are unaffected. The edition-specific source-rights and attribution review is limited to the selected materials and recorded upstream references; it is not comprehensive legal clearance.
