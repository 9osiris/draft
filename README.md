draft - speculative decoding for llm inference [educational project]

disclaimer:
this is not a model server. there is no real model in here, the
"models" are hash functions that return deterministic next-token
distributions over a 64-token vocab, and a "forward pass" is one
dist call, not gpu time. i built it to understand how speculative
decoding actually works, not to serve anything. dont use it for real
inference.

why i made this:
the rest of the inference lane was done: tokkit turns text into
tokens, flash mixes them, kvblocks caches the keys and values,
batchd decides which sequences run together. the one classic trick
missing was speculative decoding, where a small draft model guesses
a few tokens ahead and the big model checks them all in one pass.
the idea is simple but the details are where it gets interesting:
greedy mode has to produce exactly the same tokens as plain greedy
decoding, no exceptions, and sampled mode has to keep the target
distribution exactly, which means the accept rule is min(1, p/q)
and a rejection samples from the residual norm(max(0, p-q)), not
just from the target. i wrote the fake models so the draft agrees
with the target on a tunable fraction of prefixes, then measured
what that buys. the honest result is in the bench table: bigger k
is not always better, a bad draft at k=16 is slower than plain
greedy because every rejected token still cost a draft forward.
c++ because the inference lane is c++ now.

the guide:
build it:
  make

run the tests:
  make test

watch one decode run:
  ./draft demo
  ./draft demo --k 8 --agree 0.95 --tokens 24

check the invariants:
  ./draft verify

sweep draft lengths and agreement:
  ./draft bench

flags:
  demo takes --k, --agree, --tokens, --seed, --prompt (like 5,12,7).
  bench takes --tokens and --seed. agreement is the fraction of
  prefixes where the draft is left untouched, not the acceptance
  rate: once the draft drifts off the target path the later tokens
  keep missing, so acceptance compounds down with k.

how it works:
  each round the draft model proposes k tokens, one draft forward
  each. then the target scores every proposed position in one
  parallel pass (one target forward, k+1 positions). greedy mode
  keeps the longest prefix where the draft matches the target
  greedy token, then takes one bonus token from the target at the
  first mismatch, or after the whole draft when everything matched.
  sampled mode accepts each proposed token with probability
  min(1, p/q) and on rejection samples from the residual
  norm(max(0, p - q)); when everything is accepted the bonus comes
  from the target. token 0 is eos and ends the run. stats count
  target forwards, draft forwards, proposed, accepted, tokens per
  target forward, and a speedup estimate that assumes one draft
  forward costs 0.1 of a target forward.

numbers from this box:
  demo, k=4 agree 0.8: 24 tokens in 9 target forwards (plain greedy
  needs 24), 42% acceptance, 2.67 tokens per forward, 1.90x speedup.
  bench, 200 tokens, agree 0.95: k=4 gives 4.65 tokens per forward
  and 3.32x speedup, k=16 gives 11.76 tokens per forward and 4.52x.
  bench, agree 0.5: k=4 gives 1.87 tokens per forward and 1.34x,
  k=16 drops to 0.75x, slower than not speculating at all.

follow-ups:
  tree speculation (branch the draft, verify all paths in one pass),
  adaptive k that grows and shrinks with the acceptance rate.
