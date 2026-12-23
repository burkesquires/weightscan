# Reproduce the 1.5B challenge

## Verify the recorded results

Run these commands from the repository root with NumPy installed. They use the recorded answers and require no model download.

```sh
python tools/analyze_difficulty.py --selection
python tools/analyze_difficulty.py --check
python -m unittest tests.test_difficulty
```

The first command uses only the calibration answers and the prior model and protocol identifiers. For each operation it picks the two bands closest to 65% correct across the two baselines. The [design](PLAN.md) specifies the distance measure and tie rule. The second command confirms that the selection matches the frozen test, rechecks each answer and recomputes the comparison and map.

With Matplotlib installed, run `python tools/plot_difficulty.py figures` to redraw both charts from the verified reports.

Each report contains every answer, including wrong ones. The verifier rebuilds the corresponding record bytes and checks their digests. It also matches the eight previously tested gate restorations and four joint checkpoints per recipe to the earlier [transfer study](../transfer/README.md). The additional twenty mixed-model reports each cover one different gate. A missing report prevents a complete map.

These tests check the consistency of the evidence. Verifying the actual tensor bytes requires the model files. An answer record alone cannot authenticate model execution.

## Run inference locally

Use the same trusted [1.5B FP16 GGUF and llama.cpp binaries](../transfer/REPRODUCE.md#run-the-models) as the transfer study. In this example the source is `large.gguf`. The commands require a Unix socket, a compatible local CPU runtime, a new output directory and room for temporary checkpoints. They run the two conversions sequentially to limit disk usage. The Weightscan CLI itself performs no inference.

```sh
set -e
bin=/Applications/Ollama.app/Contents/Resources
mkdir -p study/calibration
"$bin/llama-quantize" --pure large.gguf study/pure.gguf Q4_0 4
"$bin/llama-quantize" large.gguf study/mixed.gguf Q4_K_M 4
for name in pure mixed; do
  python tools/record_llama_math.py "study/$name.gguf" --difficulty \
    --server "$bin/llama-server" > "study/calibration/$name.json"
done
python tools/analyze_difficulty.py --folder study --selection
```

Check the selection before running the challenge. The four bands in this version are fixed. Different calibration outcomes call for a separately versioned test if the selection changes.

```sh
set -e
bin=/Applications/Ollama.app/Contents/Resources
python tools/transfer_gates.py large.gguf study/mixed --challenge --recipe Q4_K_M --all-gates \
  --server "$bin/llama-server" --quantizer "$bin/llama-quantize"
python tools/transfer_gates.py large.gguf study/pure --challenge --recipe Q4_0 \
  --server "$bin/llama-server" --quantizer "$bin/llama-quantize" \
  --source-record study/mixed/records/source.json
python tools/analyze_difficulty.py --folder study > study/summary.json
diff -u docs/pilot/difficulty/summary.json study/summary.json
```

The runner checks the source digest before converting it, starts a fresh local process for each run and verifies every restoration before releasing its temporary checkpoint. Both recipes share one FP16 reference. Each baseline and each joint intervention has a separate repeat. Every single-gate intervention is run once. The mixed map reuses the eight matched singles, so the map contains exactly one run per block.

In the original run, the conversion for block 27 stopped before inference. We rebuilt that single checkpoint using the same conversion arguments, reused the verified source and baseline records, and ran the recorder and tensor checks separately. All 28 mixed gate results passed the same checks.

To generate a blank paired record for another recorder, use `weightscan audit-math large.gguf --template --difficulty` or `weightscan audit-math large.gguf --template --challenge`. The [arithmetic guide](../../ARITHMETIC.md) covers the required fields.
