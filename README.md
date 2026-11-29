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

watch one tree decode run:
  ./draft demo --branch 2 --depth 3 --agree 0.8

check the invariants:
  ./draft verify

sweep draft lengths and agreement:
  ./draft bench

sweep tree shapes:
  ./draft bench --tree
  ./draft bench --tree --agree 0.5

flags:
  demo takes --k, --agree, --tokens, --seed, --prompt (like 5,12,7).
  demo with --branch B --depth D runs tree speculation instead of the
  chain: the draft proposes B alternatives at each of D levels.
  bench takes --tokens and --seed. bench --tree takes --agree and
  sweeps branch/depth shapes at that agreement. agreement is the fraction of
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

  tree speculation is the same idea with a branched draft: instead
  of one chain of k tokens, the draft proposes the top B tokens at
  each of D levels, so the tree holds up to B + B^2 + ... + B^D
  tokens and the target verifies all of them in one pass. the walk
  follows the child that matches the target greedy token at each
  level, so a draft that is almost right still gets accepted: with
  this fake draft, the target token is always the draft's first or
  second choice, so a branch 2 tree gets the full depth + 1 tokens
  per forward even when agreement is 0.0, where the chain gets one.
  branch 1 depth k is exactly the chain. the tree is capped at 1024
  nodes so a wild branch/depth cant hang the run, and nodes past eos
  are never expanded. sampled mode stays a chain for now, the tree
  is greedy only.

numbers from this box:
  demo, k=4 agree 0.8: 24 tokens in 9 target forwards (plain greedy
  needs 24), 42% acceptance, 2.67 tokens per forward, 1.90x speedup.
  bench, 200 tokens, agree 0.95: k=4 gives 4.65 tokens per forward
  and 3.32x speedup, k=16 gives 11.76 tokens per forward and 4.52x.
  bench, agree 0.5: k=4 gives 1.87 tokens per forward and 1.34x,
  k=16 drops to 0.75x, slower than not speculating at all.
  tree bench, 200 tokens, agree 0.8: branch 2 depth 3 (14 nodes a
  round) gives 4.00 tokens per forward and 2.35x speedup, just ahead
  of the chain at k=4 (3.23, 2.30x). branch 4 depth 3 (84 nodes)
  still gets 4.00 tokens per forward but drops to 1.29x, the draft
  forwards eat the win. the tree pays off most when the draft is
  bad: at agree 0.5 the chain at k=4 is 1.34x and branch 2 depth 3
  is still 2.35x, because the second choice catches what the first
  missed.

follow-ups:
  adaptive k that grows and shrinks with the acceptance rate.
