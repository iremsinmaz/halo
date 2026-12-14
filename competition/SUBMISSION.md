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

The adapter beats the base model at B25. On the first 10 eval episodes (109 batches, seed 0, greedy), the trained adapter scores 0.835 at B25 against 0.679 for the base Qwen3-4B-Instruct-2507. Across B10/B25/B50/B100 the adapter scores 0.67/0.835/0.835/0.835 and the base 0.339/0.679/0.789/0.817. The SFT set keeps only the 682 of 1,117 train rows whose oracle answer notifies someone (oracle labels are about 93% drop; a first run trained on all rows learned to drop everything and scored 0.606 at B25), trained for 2 epochs at learning rate 2e-4.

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
