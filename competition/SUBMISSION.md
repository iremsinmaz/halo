# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: none
- Team lead: @iremsinmaz
- Branch of the public fork that holds the final code: work

## What changed and why

SwarmSignal asks which board posts each agent in a team should get pushed now, kept in its inbox or not routed,
under a token budget. `competition/swarmsignal/` holds a deterministic ProjectDAG environment (a module graph,
agents with ordered integration steps, deadlines and blockers, and posts with interface changes, superseded
versions, reposts, internal-only changes, completions and chatter), a budget-enforcing rollout, a counterfactual
oracle that labels each fact by replaying the agent with it notified, in the inbox or dropped, the pull-only,
broadcast and lexical baselines, a direct-JSON router prompt with a strict parser, and the eval. The aim was to
post-train gpt-oss-20b on the oracle's decisions with Halo; that training did not happen before the cutoff.

## Result

Negative result. On the first 10 eval episodes (109 batches, seed 0, greedy), the trained adapter scores 0.606 at B25 against 0.679 for the base Qwen3-4B-Instruct-2507: it returns valid JSON on every batch but notifies no one (critical recall 0.0), so it falls back to pull-only. The base model is invalid on 40% of batches but reaches critical recall 0.54. Across B10/B25/B50/B100 the adapter scores 0.330/0.606/0.624/0.624 and the base 0.339/0.679/0.789/0.817. The likely cause is label imbalance in the SFT data (93% of the 14,464 routing labels are drop, 4% notify), which one epoch at loss 0.08 learned too well; this was not fixed before the deadline.

For reference, on the 40 frozen eval episodes
(439 agent routing batches), task success at B25, the share of agents finishing by their deadline with 25% of the
tokens of unbudgeted broadcast (deterministic, CPU only):

- B25 pull-only: 0.544
- B25 broadcast: 0.417
- B25 lexical router: 0.658
- B25 counterfactual oracle: 0.982

The gap between the lexical router and the oracle is the room a trained router would have.

## How to reproduce

```bash
PYTHONPATH=competition python -m swarmsignal.evaluate --data competition/swarmsignal/data/eval.jsonl --arms pull,broadcast,lexical,oracle --out /tmp/swarmsignal-eval
```

Pure Python, no GPU, under a minute. `--arms model` with `--base-url` scores any OpenAI-compatible router.

## What it builds on

The idea of a personalised For You feed for agents: https://x.com/IshaanGoyal05/status/2130821580427243916

## Limits

A deterministic simulator, not real LLM agents; the oracle follows its rules. One routing moment per episode.
The model arm and the SFT path are untested end to end, and no checkpoint was trained.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @iremsinmaz, 2026-12-10
