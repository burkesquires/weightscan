# Transfer design

## Question

Does restoring the same two feed-forward gates improve arithmetic enough to outperform other restorations of the same size when we change the model, conversion recipe, or both?

## Comparisons

Use the existing [120-question replication suite](../replication/README.md) and the same four pairs. The 0.5B pure Q4_0 condition comes from that study. Reuse its questions to compare the other conditions on exactly the same inputs. This is a follow-up to a known result. The plan is a record of the design and is not an independently timestamped preregistration.

| Qwen2.5 Instruct | Pure Q4_0 | Mixed Q4_K_M |
| --- | --- | --- |
| [0.5B source](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | Reference | Change recipe |
| [1.5B source](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | Change checkpoint | Change both |

Use blocks 0 and 11 as the target and 2 and 13, 7 and 18, and 12 and 23 as controls. Every pair has the same spacing. Verify gate shapes, storage types and byte costs within each condition. Use literal indices in both models. Block 11 lies at a different relative depth in a 28-block model than in a 24-block model. Model size, training and architecture can all affect cross-checkpoint results.

## Outcomes

- Compare the target's number correct with the mean of the three control scores on the same questions. Show the three controls separately to reveal any single unusually weak control.
- Measure the target's gain over the unmodified conversion. Show fixes and lost successes separately, including how many questions could possibly improve.
- Report each single gate and the interaction, defined as the pair's gain minus both single gains. A positive interaction can occur when both single scores fall.
- Keep the four conditions separate. Resample the questions within each of the four 30-item groups, preserving the model responses for each sampled question across all runs. Use 20,000 such resamples and report the central 95% range. This describes sensitivity to which questions appear. It cannot establish generalization to another model or a new task. The three controls were selected deliberately, not randomly.

## Checks

Use the [same prompts and CPU runtime](../README.md#reproduce-the-pilot). Require all 120 correct question IDs, complete direct answers, exact source and baseline file digests, and identical baseline and joint repeats. Keep every error. Verify one tensor per single intervention and exactly those two tensors in the pair. Keep all other tensors and the baseline metadata fixed. Withhold a comparison if any control is missing or incompatible. Use the observed GGUF encodings even when conversion falls back to another storage type.
