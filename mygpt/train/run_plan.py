"""Module 15 — arithmetic for a measured training plan. YOU write the def line too.

CONTRACT
========
plan_run(token_budget: int, total_batch_size: int, B: int, T: int,
         world_size: int, tokens_per_sec: float, hourly_usd: float,
         overhead_fraction: float = 0.2) -> dict

All five integer arguments must be positive Python ints (bool is not an int here).
The token budget must cover at least one complete optimizer step. total_batch_size
must be divisible by B*T*world_size. tokens_per_sec is MEASURED GLOBAL throughput
from a warmed-up pilot, not a per-GPU rate. It must be finite and > 0.
hourly_usd and overhead_fraction must be finite and >= 0. Invalid inputs raise
ValueError naming the offending field; nondivisibility names total_batch_size.

Return exactly these keys, with int values for the first three and float values
for the last three:
  grad_accum: micro-steps per optimizer step on each rank
  max_steps: largest whole optimizer-step count within token_budget
  trained_tokens: total tokens processed over max_steps
  training_hours: trained_tokens / measured global rate, expressed in hours
  planned_hours: training_hours plus the fractional overhead allowance
  compute_usd: planned_hours at hourly_usd

This estimates COMPUTE ONLY. Storage, backups and preparation must be itemized
separately in RUN_PLAN.md (hourly_usd may be 0 on a machine you own). The allowance is an estimate, not a runtime cap.
Example: plan_run(36000, 1000, 5, 20, 2, 10.0, 2.0, 0.25)
returns {grad_accum: 5, max_steps: 36, trained_tokens: 36000, training_hours: 1.0,
planned_hours: 1.25, compute_usd: 2.5}.
Do not launch anything from this function. Allowed: Python arithmetic and math.
"""
import math

# Write your code below this line.
