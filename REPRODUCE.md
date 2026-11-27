# Reproducing the frozen MP3 agent

Extract the source and adapter ZIPs into separate directories. Use the unmodified official MP3_SQL_student_package. Provision Qwen/Qwen3-0.6B at revision c1899de289a04d12100db370d81485cdf75e47ca, including its original tokenizer. On Linux use CPython 3.11.14 with SQLite 3.50.4 and extension-loading support. Prepare the dependencies in requirements.txt before offline evaluation. The measured environment used PyTorch 2.7.1+cu128 on CPU. An existing environment may supply these packages via PYTHONPATH.

From the extracted source directory, replace the three absolute paths with your own.

```bash
export MP3_PACKAGE=/absolute/path/to/MP3_SQL_student_package
export MP3_BASE_MODEL=/absolute/path/to/pinned-model
export MP3_ADAPTER_DIR=/absolute/path/to/extracted-adapter
python -m pip install -r requirements.txt
python reproduce.py validation reproduced/validation
python reproduce.py test reproduced/test
```

Each run needs a fresh destination. Expected formal scores are 99/120 and 185/240. Compare per_question in the score JSON and predictions in the prediction JSON. Timing fields can differ. The wrapper adds the source and official package to PYTHONPATH, limits CPU affinity to four cores, disables network model loading, and invokes the official predictor and scorer. The model loads the base in float32 with local_files_only=True, trust_remote_code=False and use_safetensors=True, and attaches the two-file adapter with PEFT in evaluation mode. The entry point is submission.py:create_agent with no checkpoint argument. Outputs inside this archive belong to the frozen run. records/ contains the final model and repair logs and measured resources. training/ contains the selected training run and provenance.
