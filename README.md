# Dase7506_MP3

Frozen DASE7506 MP3 SQL repair agent built around deterministic SQL repairs, execution feedback, and a Qwen3-0.6B LoRA adapter.

## Submission downloads

Use the two explicit ZIP assets from [release v1.0.0](https://github.com/binghuaren96/Dase7506_MP3/releases/tag/v1.0.0) for the course submission.

| Artifact | Download | Contents |
| --- | --- | --- |
| Source ZIP | [mp3-source-99-185.zip](https://github.com/binghuaren96/Dase7506_MP3/releases/download/v1.0.0/mp3-source-99-185.zip) | Agent code, dependencies, report, reproduction instructions, training records, final run records and official test outputs |
| LoRA ZIP | [mp3-lora-epoch2.zip](https://github.com/binghuaren96/Dase7506_MP3/releases/download/v1.0.0/mp3-lora-epoch2.zip) | Exactly `adapter_model.safetensors` and `adapter_config.json` |

The source ZIP is the frozen submission export. GitHub's automatically generated source archives are separate artifacts. Select the unchanged local `test-score.json` on the course submission form. A copy is available at [outputs/test-score.json](outputs/test-score.json).

## Final official results

| Split | Correct | Accuracy | Charged calls | Completions |
| --- | ---: | ---: | ---: | ---: |
| Validation | 99 / 120 | 82.50% | 433 | 46 |
| Test | 185 / 240 | 77.08% | 884 | 138 |

The agent uses at most 8 charged calls and 6 completions per question. Inference runs offline on Linux CPU with at most four threads. The frozen exported package was independently rerun on all 240 test questions: all full predictions and per-question scores matched the archived run. See [freeze-verification.json](freeze-verification.json).

## Repository contents

- [report.pdf](report.pdf) documents the design, controlled ablations, training, evaluation, limitations and external assistance.
- [submission.py](submission.py) exposes `create_agent`; [policy.py](policy.py) contains the final binding intervention.
- [REPRODUCE.md](REPRODUCE.md), [reproduce.py](reproduce.py) and [requirements.txt](requirements.txt) describe and run the pinned evaluation environment.
- [training/](training/) contains training code, configuration, logs and data provenance.
- [records/](records/) contains generation logs, repair logs, measured resources and result summaries.
- [outputs/](outputs/) contains the unchanged official test predictions and scores.
- [SHA256SUMS](SHA256SUMS) records the two submission ZIP checksums.

## Model and reproducibility

Base model: `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`. The selected adapter is epoch 2, with LoRA rank 8, alpha 16 and dropout 0.05 on `q_proj`, `k_proj`, `v_proj` and `o_proj`. Only official training data was used for LoRA training; details and split provenance are in the report and training records.

Obtain the official MP3 student package and pinned base model separately, then follow [REPRODUCE.md](REPRODUCE.md). The repository and release omit the official dataset, base model, environments and caches. The adapter is distributed as a separate release asset.
