# Integration boundaries

## Prime-RL

`PrimeRLAdapter.apply` projects a pinned bundle into Prime-RL's
`inference.vllm_extra` configuration and attaches the bundle ID. No Prime-RL
fork is needed for initial inference configuration.

The rollout orchestrator should:

1. acquire a lease before sampling;
2. keep the target policy, tokenizer, engine, and speculator fixed for the
   rollout or decision chunk;
3. batch events after turns;
4. release the lease after terminal or truncated completion;
5. publish a new bundle when a synchronized policy checkpoint becomes active.

An upstreamable callback interface can replace this small boundary later.

## vLLM and DSpark

`VLLMAdapter.engine_arguments` generates model, tokenizer, and speculative
configuration. Any speculative bundle must declare strict rejection sampling.
The target-policy log probabilities, not draft log probabilities, remain the
training evidence.

## Verifiers and AgentENV

`EnvironmentRecorder` builds neutral rollout events from an active lease. It
does not import either environment framework. Environment packages map their
native callbacks into these events and retain domain-specific payloads under
versioned environment contracts.

## Factorio

Factorio remains one environment consumer. It should emit reward vectors,
progress comparisons, actor state, and exhaustive termination causes. Death,
train collision, timeout, stuck state, infrastructure loss, invalid programs,
and verifier failures remain distinct causes rather than collapsing to reward 0.

