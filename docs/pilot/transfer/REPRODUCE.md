# Reproduce the gate transfer study

## Check the reports locally

From the repository checkout with NumPy installed, run the following checks. They require no model download. The first checks the original studies and control data. The second checks all 16 joint reports, including every single trial, and recomputes the summary. The third runs the study tests.

```sh
python tools/check_sensitivity_pilot.py --replication docs/pilot/replication
python tools/analyze_transfer.py --check
python -m unittest tests.test_pilot_evidence tests.test_transfer
```

Use `python tools/analyze_transfer.py` to print the full summary. With Matplotlib installed, use `python tools/plot_transfer.py transfer.png` to redraw the comparison.

The verifier independently scores the supplied answers, reconstructs the hashes of the run records, checks repeat equality, and compares question IDs, protocols, storage costs and source evidence across conditions. These checks establish internal consistency. They cannot establish that a supplied record came from an actual model execution. Rechecking tensor payloads requires the checkpoints.

## Run the models

Use trusted local copies of the [0.5B FP16 GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-fp16.gguf) and [1.5B FP16 GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-fp16.gguf). The runner checks the pinned SHA-256 values before conversion. Use the [original runtime and quantizer](../README.md#reproduce-the-pilot) to reproduce these file identities. Other builds can change conversion layouts and recorded answers. The published checker expects the recorded quantizer build.

Place the original weights in the working directory as `small.gguf` and `large.gguf`. Keep the output directories separate from published results. The example runs one condition at a time. Allow space for both original weights plus a baseline and three converted models during each comparison. The recorder starts a new local server on a private Unix socket for each run. It requires compatible llama.cpp binaries and the flags in [the recorder](../../../tools/record_llama_math.py). The command-line analysis itself never executes models.

```sh
set -e
bin=/Applications/Ollama.app/Contents/Resources
mkdir -p study/transfer
python tools/transfer_gates.py small.gguf study/replication --recipe Q4_0 \
  --quantizer "$bin/llama-quantize" --server "$bin/llama-server"
python tools/transfer_gates.py small.gguf study/transfer/small-mixed --recipe Q4_K_M \
  --quantizer "$bin/llama-quantize" --server "$bin/llama-server"
python tools/transfer_gates.py large.gguf study/transfer/large-pure --recipe Q4_0 \
  --quantizer "$bin/llama-quantize" --server "$bin/llama-server"
python tools/transfer_gates.py large.gguf study/transfer/large-mixed --recipe Q4_K_M \
  --quantizer "$bin/llama-quantize" --server "$bin/llama-server" \
  --source-record study/transfer/large-pure/records/source.json
python tools/analyze_transfer.py --pilot study > study/transfer/summary.json
diff -u docs/pilot/transfer/summary.json study/transfer/summary.json
```

The published study reuses the earlier 0.5B Q4_0 [replication](../replication/README.md) and its source evidence. We reran the smaller FP16 source for Q4_K_M and confirmed its answers matched. Both 1.5B conditions share one verified FP16 record. Each new condition has a fresh baseline, a baseline repeat, eight single restorations, four joint restorations and four joint repeats. Repeats add no questions to the score. The Q4_0 conversion uses `--pure`. The Q4_K_M conversion lets the quantizer select its mixture and records the storage types observed in the file.

The runner checks each pair before releasing its temporary files. It keeps the small run records, conversion details and reports in a new directory. Each report includes all the numerical answers in canonical order. The [analysis guide](../../ARITHMETIC.md#test-two-tensors-together) explains the individual fields.

The 0.5B mixed and 1.5B pure runs called the sensitivity analysis directly. The 1.5B mixed run and the reproduction commands above use the same analysis through the Weightscan CLI. The comparison uses the answers and model identities, so differences in JSON whitespace have no effect.
