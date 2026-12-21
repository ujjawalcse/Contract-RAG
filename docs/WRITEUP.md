# Contract Q&A over CUAD: write-up

Avathon AI/ML Hiring Challenge, scenario S2 (generative AI for enterprise documents), track D (RAG). Code, evidence and reproduction steps are in the
[README](../README.md); every experiment with its tables is in the [experiment log](EXPERIMENT_LOG.md).

## The problem

A procurement or legal-operations analyst asks factual questions of a repository of commercial contracts, for example "how much notice is needed to
stop this distributor agreement from renewing?", and acts on the answer. The outputs are not equally costly when wrong. A confident wrong answer, or one
that quietly leaves out an exception, is worse than an honest "this contract does not say", which is better than answering about the wrong contract.
So the system has to be correct and complete when it answers, abstain when the evidence is absent, show the clause it relied on, and never follow
instructions hidden in the documents it reads.

I used CUAD v1, limited to 142 supplier-side agreements. CUAD's expert-marked clause spans have character offsets, so any chunker or retriever can be
scored on the same questions. Contracts are split between dev (54) and test (88) by contract, and I tuned on dev; numbers below are on test unless stated.
Retrieval methods are compared at an equal character budget, because comparing a fixed number of chunks favours whichever method returns longer chunks.
Because a single accuracy figure would hide the failures that matter, I report correct, partial, incorrect and false-abstain separately, and I check
abstention on 40 questions the contract does not answer.

## The final design

![Final pipeline with per-stage latency and cost](architecture.svg)

This is the pipeline as it runs, in order.

0. **Ingestion (offline).** Each contract is chunked, given its header and embedded once, cached by fingerprint with a manifest; adding or editing one contract re-embeds only its own chunks (0.3 s).
1. **Router.** Decides whether the question is about a contract at all. Obvious cases go through regular expressions, then an absolute similarity
   gate, then a nearest-neighbour vote over hand-labelled intents, and only the uncertain remainder (15% to 27% of questions) goes to a small LLM
   (gemini-3.5-flash-lite). Advice, drafting requests, off-topic questions and prompt injections stop here, before retrieval or generation.
2. **Scope resolver.** Finds the contract from the company, agreement type and year in the question, with no model involved. If it cannot, it asks a
   specific clarifying question.
3. **Query rewriting.** Detects which of CUAD's 20 clause types the question is about and appends that type's description to the retrieval query.
4. **Hybrid retrieval.** BM25 and dense search (bge-small-en-v1.5) over 400-character chunks of that one contract, fused with reciprocal rank fusion,
   keeping the top 80. Each chunk is indexed with a header giving the contract and the nearest section heading.
5. **Reranking.** A cross-encoder (bge-reranker-v2-m3) rescores the 80 candidates against the original question.
6. **Context.** The best chunks fill 4,500 characters, and are then sorted back into the order they appear in the contract.
7. **Generator.** gemini-3.8-flash with a structured prompt (the "v1" prompt) returns a status (answered, not_found or refused), an answer and
   citations with verbatim quotes. The prompt treats the excerpts as untrusted data.
8. **Citation check.** Plain code verifies that each quote occurs word for word in the excerpt it cites. An answer without a verifiable citation is
   rejected.
9. **Guard (optional).** A different model (gemini-3.5-flash) audits the answer against the excerpts. It leaves the answer alone unless it finds an
   unsupported claim, a material omission or a conflict, and then makes the smallest fix, with any added fact quote-checked in code. It is off by
   default.

## What I tried, and what decided each choice

| Decision | Alternatives I tried | Result | Why this one |
|---|---|---|---|
| Search one contract | search the whole corpus | hit rate 0.21 to 0.43 | the contracts share boilerplate, so a generic query matches all of them |
| Header on indexed text | plain chunks | 0.43 to 0.57, 0.605 with section heading | a bare clause does not say which contract it is from |
| 400-character recursive chunks | 800 to 2,000 characters; parent-child; semantic chunking | 0.723, against 0.54 to 0.61 for parents and semantic | parents spend the budget on neighbouring text; semantic splitting found no useful boundaries in uniform legal prose |
| Hybrid retrieval | BM25 only, dense only | hit 57.1% against 52.1% and 53.8% (with header, 3,000 characters) | never worse, 1 to 6 points better, 20 to 30 ms |
| Clause-type rewrite (append) | no rewrite; description only | 72.3% to 82.4% at 3,000 characters | closes the gap between how users and contracts phrase a clause |
| Fixed budget, then rerank | adaptive budgets: score ratio, neighbours, per-clause-type tiers | tiers saved 16% of context but lost 5 points of hit rate | rank-fused scores are nearly flat, so they cannot signal confidence |
| Rerank top 80 at 4,500 characters | hybrid at 6,000 | hit 0.933 to 0.975 with 25% less context | a cross-encoder puts the gold chunk higher, so less text is needed |
| Layered router | embeddings only; always generate | 0 false refusals, 48 of 48 refusable stopped on test | cheap for most questions, saves a whole generation on refusals |
| Prompt v1 and citation check | v0 prompt | guardrail set 23 to 26 of 27; injections obeyed 2 of 6 to 0 | accuracy is about the same; the gain is behaviour under attack |
| Minimal-edit guard | regenerating guard | first version changed 54 of 109 answers | a reviewer that rewrites correct answers adds cost and risk |

## Results

Same 159 test questions, same generator, only retrieval changing; correctness judged against the full gold clause.

| Configuration | Correct | Partial | Incorrect | False abstain | Unanswerable abstained |
|---|---|---|---|---|---|
| 400-char chunks, hybrid, 3,000 characters | 66 | 17 | 4 | 32 | 38 of 40 |
| plus clause-type rewrite, 6,000 characters | 96 | 9 | 0 | 13 | 35 of 40 |
| plus rerank, 4,500 characters (final) | 95 | 15 | 1 | 8 | 36 of 40 |

The first four columns are out of 119 answerable questions. Retrieval was the limiting factor: in an early run with the first generator, the model was correct
78% of the time when the right clause was retrieved and 3% when it was not. Reranking brought retrieval hit from 111 to 116 of 119 and false abstains from 13 to 8, but correct answers did
not rise and partial answers went from 9 to 15, which suggests the rescued questions were answered incompletely (I did not trace them individually; different graders judged the two runs).

## Trade-offs: cost and latency

Latency was measured per stage on one Mac (router, retriever and reranker on CPU; LLM calls through the gateway), 24 random test questions, cache off,
run sequentially. Tokens are averages from the test runs. Cost uses the prices I was given: gemini-3.8-flash at $0.75 / $3.75 per million input / output
tokens, flash-lite at $0.30 / $2.50, with the guard also priced as gemini-3.8-flash.

| Stage | Median latency | Tokens in / out | Cost per call | Verdict |
|---|---|---|---|---|
| Router, rules and embeddings | 0.08 s | none | $0 | always on |
| Router LLM call | 1.4 s | 282 / 7 | $0.0001 | on 15% to 27% of questions; refusals save a whole generation |
| Hybrid retrieval | 0.02 s | none | $0 | on |
| Rerank, 80 chunks | 1.9 s | none; about 1.1 GB of memory | $0 API | on; trades latency for recall |
| Generator | 8.3 s (4.6 s in an earlier run) | 2,457 / 957 | $0.0054 | on |
| Guard | 3.9 s | 1,949 / 747 | $0.0043 | not inline |

The path without the guard took a median of 10.4 s and with it 13.8 s. The generator's time varies with the gateway's load (4.6 s in an earlier run, 8.3 s in
this one), so I treat it as a range; the local stages were steady. Reranking costs about 1.9 s and buys retrieval hit 0.874 to 0.975 at 4,500 characters
and false abstains 13 to 8. It also trims the context by roughly 350 tokens, an estimate worth about $0.0003 per question, so it is a latency-for-recall
trade, not a free one; I did not measure a GPU. An inline guard adds about $0.0043 per answered question (a 78% increase over the generator alone) and
3.9 s, for 3 edits across about 110 answers and no changed verdict, so I would run it asynchronously or on a sample of high-risk clause types and log its edits.
A refused question costs about 0.1 s, or 1.5 s when the router's LLM call is needed. I have not load-tested anything; the production design is a
request queue with per-tenant limits, one shared batching reranker service, cached router and rewrite results, and batch indexing.

## Evaluation, ingestion and monitoring

- **Retrieval metrics.** Beyond hit rate I report top-k precision, span recall and coverage for the retrieved and the reranked lists, and for the context that is actually sent. At 4,500 characters the
  reranked context has hit 0.975, span recall 0.838 and coverage 0.795, so about a fifth of the gold text never reaches the generator even when a relevant chunk does, a likely contributor to the partial answers (I did not trace them question by question). Precision is
  only 13% to 15% because most questions have one short gold span in a long context.
- **Evolving benchmark.** Versioned, append-only cases with a source, the version that added them and the fingerprint of the contract they refer to. v1 is the 318 templated questions, v2 adds 179 LLM paraphrases;
  human free-form cases can be added with their gold clause and the tool finds the offsets. Cases go stale when their contract changes.
- **Metrics and judge.** Deterministic checks (status, abstention, citation validity, key-number and qualifier recall, numbers not found in the contract) and an LLM correctness judge that is calibrated against the
  Claude labels first (84.7% agreement, kappa 0.55, stricter than the labels). A regression gate compares a run with a stored baseline. On paraphrased questions judged correctness is 63.9% against 68.1% on the templates
  (same judge), and false abstains rise from 6.7% to 9.2%.
- **Incremental ingestion.** Per-contract fingerprints and cached vectors with a manifest: a full embed of the 88 test contracts takes 43.5 s, while adding or editing one contract re-embeds only its chunks in 0.3 s.
- **Monitoring.** One trace line per question (stage decisions, timings, tokens, flags, no question text) and a summary with rates and latency percentiles that warns when a rate leaves its expected band. There is no
  dashboard or alert delivery yet.

Two smaller checks belong here. The recall ceiling of the 80-candidate pool is hit 0.975 and span recall 0.929, against 0.975 and 0.838 achieved at 4,500 characters, so the larger loss is in selection, not in the pool. Removing repeated
text from the context changed 6% to 12% of contexts and moved span recall by at most 0.005, so it stays off.

## What is still wrong

- **Partial answers.** 15 of 119 answers are partial. In the examples I read, a long clause (insurance, liability, IP ownership) lost one qualifier or the
  post-termination part; I did not classify all 15. Raising recall did not reduce them.
- **Templated questions.** The 318 questions are generated from CUAD labels, so scoping, type detection and rewriting look better than they will on real
  phrasing (type detection falls from 96% to 83% on hand-written paraphrases). The rewrite and rerank gains are probably overstated; LLM paraphrases of the questions cost about four points of judged correctness.
- **Small sample and one judge family.** Differences of a few answers are noise, runs were single, and all verdicts come from Claude with no human
  check. The configuration was visible to the judge.
- **Unanswerable questions.** 3 of 40 were answered with partial clause content plus a caveat, which a user could over-trust.
- **Cross-references.** Clauses that point to a schedule that was not retrieved are flagged by the guard, not repaired.

## Open items

The most important, in order: free-form benchmark cases written by a person, because the templated questions flatter the results; a human check of about 20 to 30 judge verdicts and repeated runs for variance; a
classification and fix for the partial answers (answer templates, a completeness check on long clauses, targeted retrieval of referenced schedules); a stronger embedder for the dense side (gemini-embedding-001
needs the Gemini key, since the gateway rejects embeddings); and a load test with a shared reranker service. The full list, with the cost, ingestion, monitoring and data-governance items, is in
[README section 9](../README.md).
