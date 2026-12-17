# Full-run plan — fill before the full run

- Code revision and environment lock hash:
- Model config, random initialization evidence, tokenizer agreement evidence:
- Dataset source/config/revision and license attribution:
- Manifest path and SHA256, split-by-document evidence:
- Unique train/val tokens, usable train tokens and dropped tails:
- Processed token budget/steps, any repeated data:
- B / T / world size / accumulation / GLOBAL total batch:
- Warmup / schedule / optimizer / precision / attention / compiler:

| Candidate | Machine | GPUs | Measured global tok/s | Trial length | $/h (0 if owned) | Estimated hours + overhead | Compute $ |
|---|---|---|---|---|---|---|---|
| Single GPU | | | | | | | |
| Multiple GPUs in one machine | | | | | | | |

- Chosen configuration and reason:
- Itemized costs if the machine is paid: compute, preparation/pilot, disk and backup storage:
- All-in estimate and uncertainty / spend cap / maximum runtime:
- Checkpoint cadence, expected checkpoint size, retention/storage plan:
- Backup location for this run; backup verification and retrieval evidence:
- Same-world-size single-GPU/DDP resume rehearsal evidence:
- Monitoring and shutdown plan; what happens if the machine stops mid-run:
- Launch command, stop/recovery commands:

## Results (fill after execution)

- Final processed tokens/step; held-out loss; reference loss on identical data:
- Full HellaSwag acc/acc_norm and reference metrics using identical evaluator:
- Five prompt samples, sampling settings/seed, failure analysis:
- Actual wall clock and cost:
- Final checkpoint and log hashes/location; manifest/config/report preserved:
- Limitations, missed targets, and proposed next decision:
