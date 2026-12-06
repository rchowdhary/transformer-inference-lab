# Release notes — focused first edition

## Scope

The initial edition selects thirteen Python files (seven implementation/package files and six test files) and five documentation/configuration files. It is an independent edition, not a publication of the original repository history or the complete historical experimental pipeline.

## Engineering changes relative to the selected historical material

- Offline-first model loading with explicit retrieval authorization and pinned revisions, no implicit authentication or remote code, and safetensors-only loading.
- Restricted TensorRT diagnostic commands, explicitly trusted locations, bounded output, restricted child environment, and sanitized metadata.
- ONNX export into approved output roots without overwrite, using a fresh temporary artifact and structural checks. The selected classifier graph contract defaults to opset 18, two INT64 inputs (`input_ids`, `attention_mask`) with dynamic batch and sequence dimensions, and float logits of shape `[batch, 2]`; external data and input/initializer overlap are rejected. Exclusive destination creation requires filesystem hard-link support. The filesystem procedure is not race-proof.
- Shared classifier validation contract and focused safeguards tests.

## Accepted engineering verification (December 5, 2026)

| Test group | Passed |
| --- | ---: |
| Publication safeguards | 23/23 |
| ONNX export | 8/8 |
| ONNX validation | 16/16 |
| TensorRT environment | 5/5 |
| PyTorch baseline | 3/3 |
| Benchmark timing | 15/15 |
| Total | 70/70 |

The controlled Windows Python 3.11.15 run reported zero failures, errors, and skips. The dependency-preflight issue was resolved without granting subprocess permission to the blocked probes or changing installed packages. Python-level audit safeguards are not an operating-system sandbox. The environment package versions are recorded in `requirements-dev.txt`.

These results describe the accepted engineering preparation baseline. A separate assembled-edition verification, completed on December 5, 2026 before subsequent documentation-only revisions, passed the exact same 70-case population in 23.04 seconds, with zero failures, errors, skips, xfails, xpasses or deselections and successful console/JUnit reconciliation. The initial assembled-edition attempt stopped at collection on three unexpected blocked bootstrap probes; the successful corrective run refined only the verification procedure's classification, without changing the candidate or installed dependencies. Four known bootstrap probes were blocked, zero unexpected denials were reported, and the preservation guards passed.

The successful assembled-edition run used the existing Windows Python 3.11.15 CPU environment, matched all eleven recorded dependency versions, reported no active installed dependency discrepancies and confirmed CPUExecutionProvider availability. It exercised the shipped pytest configuration through a reviewed wrapper in an exact private working copy. Fresh installation and literal ordinary invocation were not verified. Neither verification establishes full historical test coverage, historical result reproduction, real GPU diagnostics or native cleanup, actual remote model retrieval, cross-platform compatibility, or a complete package installation lock. The historical 362 reported tests remain a separate population.

## Deferred materials and historical evidence

The wider experimental implementation, historical result files, and associated evidence are not included in this first edition. Existing held/excluded materials remain outside scope. No original evidence is replaced by this edition. The separate public Explorer presents historical visualizations without a claim that this edition reproduces them.

## Rights and attribution

This independent personal educational edition, developed by Ravi Chowdhary with substantial ChatGPT assistance, does not bundle model weights or datasets, raw private reports, or provider-originated API data. Third-party rights and terms remain applicable. No additional blanket open-source or open-data grant is made here. The bounded source-rights and attribution review does not establish comprehensive legal clearance; applicable rights and platform terms remain binding.
