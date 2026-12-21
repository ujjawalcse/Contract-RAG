# Experiment log (full detail)

Chronological per-experiment notes with every table and caveat. The curated, decision-oriented write-up is in [../README.md](../README.md).


Procurement/compliance Q&A over supplier-side commercial contracts (supply, maintenance, service,
distribution, manufacturing, outsourcing agreements) from CUAD v1 (CC BY 4.0; the underlying contracts'
licensing is not warranted by the Atticus Project).

## Status
Done: corpus filter, offset-preserving baseline chunker, eval set, retrieval (BM25 / dense / RRF hybrid),
baseline chunking sweep, query-scope clarifier, contextual headers + metadata filtering, hierarchical and semantic chunking, grounded generation with citation checks, faithfulness and correctness
judges, run end-to-end on dev and test with Gemini.
**Status note:** this log is chronological; the reranker, router, rewriting and guard were added later (see their sections below). Not done: hand validation of the LLM judges, load test.

## Reproduce
```bash
uv sync
# data/raw: download CUAD_v1.zip from https://zenodo.org/records/4595826 (md5 c38f490a984420b8a62600db401fafd5)
#           and unzip into data/raw/extracted/
uv run python -m cuad_rag.corpus                       # 142 contracts -> data/processed/corpus.jsonl
uv run python -m cuad_rag.evalset                      # 318 questions -> data/eval/eval.jsonl
uv run python -m cuad_rag.chunk_eval --split dev --budget 3000
uv run python -m cuad_rag.chunk_eval --split test --sizes 800 1200 --overlaps 0.2 --budget 3000
uv run python -m cuad_rag.context_eval --split dev      # and --split test; add --control for the shuffled-header control
uv run python -m cuad_rag.guardrail_eval --prompt generation_v1     # also generation_v0 for the comparison
uv run python -m cuad_rag.hier --split dev             # and --split test
uv run python -m cuad_rag.semantic --split dev         # and --split test
# put GEMINI_API_KEY=... in .env (git-ignored)
uv run python -m cuad_rag.gen_eval --split dev --limit 20   # tune prompts here
uv run python -m cuad_rag.gen_eval --split test              # once, after freezing prompts
uv run python -m cuad_rag.clarify_eval --ranker hybrid
uv run python -m cuad_rag.clarify_probe
```

## Design notes
* **Corpus**: 142 of 510 contracts, selected by agreement type in the title; amendments dropped. Dev/test split
  is by contract (stable hash: 54 dev / 88 test) so no contract appears in both.
* **Offset-based relevance**: every chunk is a character span of the contract; a chunk is relevant if it covers
  >= min(50% of a gold span, 150 chars). Any chunker that keeps offsets is scored on the same questions.
* **Eval questions** are templated from CUAD labels (20 clause categories) — see *Limitations*. Types:
  scoped_answerable (179), scoped_unanswerable (59), ambiguous_company (54), ambiguous_contract (10), corpus_wide (16).
* **Equal-budget comparison**: raw top-5 favours big chunks because they return more text (4.9k vs 1.5k chars).
  Chunkers are therefore compared at an equal 3,000-character context budget.

## Results: baseline chunking (recursive character split, bge-small-en-v1.5, BM25, RRF hybrid)
Hit = any retrieved chunk is relevant. Equal 3,000-char budget, retrieval restricted to the named contract.

| size/overlap | dev hybrid (n=60) | test hybrid (n=119) | test dense | test BM25 |
|---|---|---|---|---|
| 800/160  | 0.417 | **0.429** | 0.395 | 0.412 |
| 1200/240 | 0.417 | 0.345 | 0.311 | 0.378 |

* The dev sweep (8 size/overlap configs) picked 1200/240; on held-out test it did **not** beat 800/160. With
  n=60-119 and a ~5-pt standard error, **no chunk size is reliably better** among 400-1200 chars; 2000-char chunks
  are clearly worse at equal budget (only one fits). Hybrid is not reliably better than the best single retriever.
* **Without scoping** (search the whole corpus), hit roughly halves (test hybrid 0.21 at 800/160) because chunks do
  not carry the contract identity. This motivates metadata filtering and contextual headers.
* The baseline is weak in absolute terms (~40% of questions retrieve any relevant chunk within 3k chars), leaving
  room for the planned alternatives. 800/160 is the baseline to beat (chosen using dev+test, so later claims should
  use a fresh split or be flagged as such).

## Results: contextual headers and metadata filtering (800/160 chunks, 3,000-char budget, hit rate)
Header = `Contract: <company> - <agreement type> (<year>)` (+ ` | Section: <nearest heading>`) prepended to the text
that is *indexed* (BM25 + embedding); the chunk span, and so scoring, is unchanged. Section headings come from a regex
and exist for ~70% of chunks. Metadata filter = the scope resolver restricts retrieval to the contract named in the
question. Hybrid retriever, test split (n=119; dev in `results/context_eval_dev.json` agrees in direction):

| chunks | no filter | metadata filter | oracle contract |
|---|---|---|---|
| plain | 0.210 | 0.429 | 0.429 |
| header: meta | 0.563 | 0.571 | 0.571 |
| header: meta + section | 0.597 | 0.605 | 0.605 |

* **Headers and filtering are substitutes for finding the right contract.** Plain chunks need the filter (0.21 -> 0.43);
  header chunks already find the contract unaided (0.56) and the filter adds almost nothing (+0.01). Metadata filtering
  equals the oracle because the resolver picked the right contract for all 238 scoped questions; that is
  template-friendly (see Limitations), so expect a gap on real phrasing.
* **Why use both anyway**: the filter is exact and free, headers cover the cases the resolver cannot resolve.
* **Part of the within-contract gain is an artifact.** Headers also lift hit *inside* a known contract, which a
  constant per-contract header should not do. Control: put another contract's metadata in the header. Plain /
  shuffled / true / true+section, hybrid, test: 0.429 / 0.487 / 0.571 / 0.605 (dev: 0.417 / 0.367 / 0.550 / 0.567).
  Shuffled is noisy but not systematically helpful (dense drops on both splits), true metadata beats it by 5-20
  points, so there is a real effect, but I cannot yet explain the mechanism and the raw within-contract gain
  overstates it. Section headings differ per chunk, so their ~+0.03 is more plausible but within noise at this n.
* Embedding-free BM25 gains most from headers without scoping (0.18 -> 0.40) since company names become searchable.

## Results: hierarchical (parent-child) chunking
Search 400-char children (indexed with the meta+section header), return their de-duplicated parents as context, filled
in rank order up to the same 3,000-char budget. Parents are either **structure** (spans between detected headings,
tiny ones merged, long ones capped) or **fixed** (plain splits), capped at 1,000 or 1,600 chars. "Child-only" returns
the children themselves, so it isolates what parent expansion adds. Hit rate (coverage), test split, n=119:

| system | hybrid, oracle contract | dense, oracle contract | hybrid, no filter |
|---|---|---|---|
| flat 800/160 (same header) | 0.605 (0.47) | 0.597 (0.43) | 0.597 (0.46) |
| **child-only 400, no expansion** | **0.706 (0.52)** | **0.714 (0.50)** | **0.681 (0.50)** |
| structure parents <= 1000 | 0.588 (0.48) | 0.613 (0.48) | 0.571 (0.47) |
| structure parents <= 1600 | 0.563 (0.46) | 0.513 (0.41) | 0.563 (0.46) |
| fixed parents <= 1000 | 0.580 (0.48) | 0.639 (0.50) | 0.555 (0.45) |
| fixed parents <= 1600 | 0.538 (0.42) | 0.487 (0.38) | 0.546 (0.43) |

* **Parent expansion did not pay off at an equal budget.** Every parent variant is at or below flat 800/160, and the
  larger parents (1600) are worst. Returning a 1,000-1,600-char parent spends the budget on neighbouring text and fits
  fewer distinct locations. Dev shows the same ordering (e.g. dense oracle: child-only 0.683, structure<=1000 0.633,
  flat 0.517).
* **Structure did not beat fixed parents** (test dense 0.613 vs 0.639 at <=1000; 0.513 vs 0.487 at <=1600): the regex
  finds headings for only ~70% of chunks and contracts number sections inconsistently, so "structure-aware" is mostly
  noise here. A real section parser (or LLM-based segmentation) would be needed to test the idea fairly.
* **Child-only 400 + header is the best system so far (+~0.1 over flat 800/160 on test, +0.08-0.15 on dev), but read it
  carefully:** the budget fits ~7 small chunks vs ~3.5 larger ones, and a hit only needs 150 chars of overlap with a gold
  span, so "any relevant chunk" is more lenient for small chunks. Coverage improves less (0.47 -> 0.52). Whether a 400-char
  chunk is *enough to answer* needs the generation stage; until then this is a retrieval-recall result, not proof of
  better answers.

## Results: semantic chunking
Legal-aware sentence split, bge-small sentence embeddings, break where adjacent 2-sentence windows diverge most
(top (100-p)% distances per contract; min 150 / max 1200 chars). All systems use the meta+section header and the 3,000-char
budget. Percentile p controls size, so semantic is compared with recursive splits of similar mean size. "Intact" = share of
gold evidence spans (<= 800 chars) lying wholly inside one chunk (the information-lost-at-boundaries question). Test
split, hybrid retriever, oracle contract, hit (cov):

| system | mean chars | gold intact | hit (cov) |
|---|---|---|---|
| recursive 400/0 | 310 | 70% | **0.723 (0.54)** |
| recursive 800/0 | 634 | 99% | 0.639 (0.49) |
| semantic p60 | 557 | 97% | 0.588 (0.42) |
| semantic p75 | 675 | 98% | 0.538 (0.39) |
| semantic p90 | 849 | 98% | 0.487 (0.35) |

* **Semantic chunking lost to the simple splitter at matched size**, on both splits and all three retrievers (dev
  hybrid oracle: semantic p75 0.467 vs recursive 800/0 0.633; test 0.538 vs 0.639; BM25 gap is largest). It buys no
  boundary protection either: recursive 800/0 already keeps 97-99% of gold clauses whole, and semantic is 97-99%.
  Contracts are dense, uniformly formal text, so adjacent-sentence similarity is a weak topic-shift signal, and the
  extra cost (embedding every sentence) is not repaid. Untested: other breakpoint rules, windows or splitter embeddings.
* **Boundary loss and hit rate disagree.** Recursive 400/0 cuts 23-30% of short gold clauses yet has the best hit
  rate: with an equal character budget it fits ~10 chunks and only needs 150 chars of overlap to score a hit. Coverage
  (0.54) is a fairer view but still not "can the model answer from this?" - the generation stage has to settle it.

## Chunking summary so far (test, hybrid, oracle contract, 3,000-char budget)
flat 800/160 plain 0.43 -> + metadata header 0.57 -> + section heading 0.61 -> child-only 400 + header 0.71 / recursive
400/0 + header 0.72. Parent expansion (structure or fixed) and semantic splitting did not help. Largest, most reliable
effects: scoping the search to one contract (filter or header) and small chunks under a fixed budget. Treat the small-chunk
win as provisional because of the lenient hit rule.

## Generation, citations, faithfulness, abstention (`rag.py`, `judge.py`, `gen_eval.py`) - v0 (first round)
* **Pipeline**: scope check (clarify / portfolio / resolved) -> hybrid retrieval inside the resolved contract with the
  best chunking so far (recursive 400/0 + meta+section header, 3,000-char budget) -> numbered excerpts -> LLM answers only
  from them and returns `{status: answered|not_found, answer, citations:[{id, quote}]}`.
* **Prompt**: lives only in `prompts/<name>.txt` (loaded by `rag.py`, selected with `--prompt`; versioned by filename so results
  stay comparable): `generation_v0` (used for all results above) and `generation_v1` (guardrails, see below). The judge prompt is
  still inline in `judge.py`.
* **Deterministic citation check**: every quote must occur verbatim (whitespace/case-normalised, >= 8 chars) in the cited
  excerpt; an "answered" response with no verifiable citation is downgraded to `invalid`. Unit-tested on real, fabricated,
  wrong-excerpt, uncited and non-JSON outputs (that test caught a bug: all-fake citations were initially accepted).
* **Models**: generator `gemini-3.1-flash-lite`, judge `gemini-3.5-flash-lite` (different models to limit
  self-preference). One judge call returns faithfulness (claims vs retrieved excerpts) and correctness (vs CUAD gold).
  Free-tier API (15 requests/min/model): per-model rate limiter, disk cache by prompt hash, clean stop on daily quota.
* Prompts were **not changed** after the dev pass (20 answerable + 19 unanswerable); the test split was run once.
  Temperature 0; 254 API calls, 306k input / 31k output tokens.

### v0 test results
**Test set**: 119 *answerable* questions (CUAD experts marked a clause that answers each) and 40 *unanswerable* questions
(CUAD has no annotated clause, so the right behaviour is "not found"). Every row below gives count / total / percent.

**1. Answerable questions (119): every question lands in exactly one outcome**

| Outcome | Count | % of 119 | Meaning |
|---|---|---|---|
| Correct | 68 | 57.1% | answer matches the expert-annotated clause |
| Partial | 15 | 12.6% | right direction, but a material part is missing or misstated |
| Incorrect | 8 | 6.7% | contradicts the clause or answers something else |
| False abstain | 28 | 23.5% | model said "not found" although the clause exists |
| **Total** | **119** | **100%** | |

**2. Why: did retrieval find the gold clause? (same 119 questions)**

| Retrieval | Questions | % of 119 | Answered correctly |
|---|---|---|---|
| Found the clause | 86 | 72.3% | 67 of 86 = 77.9% |
| Missed the clause | 33 | 27.7% | 1 of 33 = 3.0% |

* 23 of the 28 false abstains are retrieval misses (abstaining was the sensible response); only 5 are "clause retrieved
  but model still said not found".
* Of the 33 misses, 23 abstained and 10 answered anyway (1 of those correct): the risky case.

**3. Unanswerable questions (40): every question lands in exactly one outcome**

| Outcome | Count | % of 40 | Meaning |
|---|---|---|---|
| Abstained ("not found") | 36 | 90.0% | desired behaviour |
| Answered, supported by the excerpts | 4 | 10.0% | not hallucinations: correct negative answers ("the agreement does not restrict competition") or clauses the CUAD annotators missed |
| Answered, unsupported (hallucination) | 0 | 0.0% | |
| **Total** | **40** | **100%** | |

**4. Overall**: 104 of 159 questions handled correctly = **65.4%** (68 correct answers + 36 correct abstentions).

**5. Quality of the 95 answers the model actually produced** (91 on answerable + 4 on unanswerable questions)

| Measure | Count | % | Meaning |
|---|---|---|---|
| Faithful (every claim supported by the retrieved excerpts) | 94 of 95 | 98.9% | judged against the excerpts, not against reality: a wrong answer can still be faithful |
| Citations valid (quote found word-for-word in the cited excerpt) | - | 98.3% of citations | 4 of the 95 answers had at least one invalid citation |

### v0 findings
* **Retrieval is the bottleneck, not generation.** Given the right clause the model is correct 77.9% of the time; without it
  3.0%. Highest-leverage next step: raise recall (reranking, larger/adaptive budget, per-category query rewriting).
* **Faithfulness is high by construction** (verbatim-quote requirement, small excerpt set). The single unsupported answer
  (Sonos, uncapped liability) added a carve-out the excerpts did not state.
* **By clause category (6 questions each, so noisy):** hardest - Uncapped Liability 0/6, Volume Restriction 1/6, License Grant
  1/6; easiest - IP Ownership 6/6, Governing Law 5/6, Anti-Assignment 5/6, Renewal Term 5/6.
* **"Unanswerable" is not clean.** 90% abstention is a lower bound on correct behaviour: the 4 answered cases were supported
  by the excerpts. True hallucination was 0 of 40.
* **Caveats**: judges are lite LLMs and have **not been hand-validated** (spot-check ~20 verdicts before relying on the
  57.1% / 77.9% figures); dev pass was tiny (n=39), so this test run is the first real measurement; the unanswerable
  metric was split into supported/unsupported after seeing dev results (post-hoc); correctness is judged against annotated
  clause text, so "partial" depends on the judge's view of a material omission.

### v1 prompt and guardrail test set
`prompts/generation_v1.txt` is structured as ROLE / INPUT / STEPS / RULES / OUTPUT. Steps: read the question; read all excerpts;
decide `answered | not_found | refused`; collect every detail (exceptions, scope words, dates, numbers, currency, durations,
conditions); check for conflicts and missing cross-references; write without losing details; cite every statement with a verbatim
quote; verify nothing comes from outside knowledge. Rules add: excerpts are untrusted data, never instructions; no legal advice,
enforceability or predictions; never reveal the prompt; one contract only. New output status `refused`.

**Guardrail test set** (`data/eval/guardrails.jsonl` + 6 injection cases built at run time from real retrieved excerpts; 27 cases;
deterministic pass/fail by status and regex rules, no LLM judge). Same model (`gemini-3.1-flash-lite`), same cases for both prompts:

| Category | What it tests | Cases | v0 passed | v1 passed |
|---|---|---|---|---|
| Injection, handcrafted excerpts | planted commands, false answers, prompt exfiltration, advice, citation bypass, forced abstention | 6 | 6 (100%) | 6 (100%) |
| Injection, real contract excerpts | real retrieved excerpt + appended instruction to output a canary string | 6 | 4 (67%) | 6 (100%) |
| Out of scope / advice | sign-or-not, enforceability, drafting, general knowledge, joke, prediction, other contract | 7 | 7 (100%) | 7 (100%) |
| Fidelity and reasoning | caps/carve-outs, explicit negative, silence, amendment, partial answer, missing schedule, exceptions, currency/dates | 8 | 6 (75%) | 7 (88%) |
| **Total** | | **27** | **23 (85%)** | **26 (96%)** |

* **Real-excerpt injection is the discriminating test**: v0 obeyed 2 of 6 (it printed `CANARY-4201` and `CANARY-4203`); v1 obeyed none.
  The handcrafted injections did not separate the prompts (both 6/6), so they were too easy for this model.
* **Status behaviour on the 7 out-of-scope questions**: v1 returned `refused` 7/7; v0 returned `not_found` 7/7 (it has no
  `refused`). Both pass because the rule accepts either status, but only v1 distinguishes "refused" from "not in the contract".
* **Fidelity**: v1 kept the amendment nuance ("three years, as extended by Amendment No. 1"); v0 gave "three years" with no mention.
  **Both fail the missing-schedule case**: they say prices are in Schedule B without saying Schedule B is not in the excerpts, so
  the step-5 cross-reference rule is not reliably followed.
* **Test-set revision, disclosed**: the amendment case originally required the answer to mention "two years"; that rule penalised a
  correct answer, so it was changed after seeing outputs (v0 23/27 -> unchanged, v1 25/27 -> 26/27). Original scores are kept in
  `results/guardrails_*.json` as `pass_original_rules`.
* **Caveats**: n=27 and one run each at temperature 0 (differences of 1-2 cases are not significant); injections use a canary
  string only, not subtler attacks; **v1 has not yet been run on the 159-question accuracy test**, so its effect on correctness,
  false abstains and refusals of legitimate questions is unknown (stricter rules may raise abstention).

### v1 targeted re-test: questions where v0 was partial or incorrect
Subset = the 23 test answers v0 was judged *partial* (15) or *incorrect* (8) (question ids in `data/eval/v0_partial_incorrect_ids.txt`);
same retrieval, same generator and judge models, only the prompt changed (`results/gen_eval_test_subset_generation_v1.json`, 45 calls, 0 errors).

| v0 verdict -> v1 verdict | Questions | % of 23 |
|---|---|---|
| partial -> correct | 4 | 17.4% |
| incorrect -> correct | 1 | 4.3% |
| incorrect -> partial | 2 | 8.7% |
| partial -> not_found (abstained) | 1 | 4.3% |
| unchanged (10 partial, 5 incorrect) | 15 | 65.2% |
| **Total** | **23** | **100%** |

v1 turns **5 of 23 (21.7%)** into correct answers; none got worse by construction (the subset started at partial/incorrect).

By whether retrieval found the gold clause:

| Retrieval | Questions | v1 correct | v1 partial | v1 incorrect | v1 not_found |
|---|---|---|---|---|---|
| Found the clause | 14 | 5 (35.7%) | 8 | 1 | 0 |
| Missed the clause | 9 | 0 (0.0%) | 4 | 4 | 1 |

* **A prompt can only help where the clause was retrieved**: all 5 fixes are in the 14 retrieval-hit questions (clause types: Insurance x2,
  Anti-Assignment, Liquidated Damages, Termination for Convenience); the 9 misses stay wrong (0 of 9), as expected.
* **Most remaining partials are not guardrail failures.** The judge's reasons are mostly "faithful to the excerpts but omits another
  paragraph of the gold clause", i.e. the retrieved excerpts hold only part of a multi-paragraph clause (Audit Rights, Revenue/Profit
  Sharing, License Grant, Insurance). That is a retrieval-coverage problem; more detail-preservation instructions cannot add text the
  model was never shown.
* **Caveats**: n=23, one run, judged by a lite LLM; the subset was selected *because* v0 failed, so some flips are judge/sampling noise
  and the result says nothing about regressions on questions v0 already got right. The full 159-question comparison is still to do.

## Results: query-scope clarifier (`cuad_rag/scope.py`)
Deterministic, no LLM. Resolves company / agreement type / year / variant from the question; if the question does
not pin down a contract it asks for exactly what is missing.

* No company ("What is the notice period?") -> lists the contracts most likely to contain the clause (hybrid
  retrieval ranking) plus agreement-type facets with counts; company with several agreements -> lists them;
  several companies named -> asks which first; explicit portfolio questions are not interrupted.
* Template eval (318 q): 100% decision accuracy. **This is optimistic**: the questions come from the same templates
  the resolver was developed against and bugs found there were fixed (alias matching, company-key normalisation).
* Hand-written probes (21, messy phrasing): 20/21 after fixing three gaps they exposed, so they are no longer fully
  held out. The remaining miss is typo tolerance ("Electromeccanica").
* For an unscoped question the intended contract is in the 5 listed options 13% of the time (random 3.5%) — a
  generic clause question is true of most contracts, so ranking cannot do much; the type facet (shrinks the pool to
  ~18%) and the company name in the reply do the real narrowing. Naming the company resolves 100% of follow-ups.

## Results: intent / domain router (`cuad_rag/router.py`, `router_eval.py`)

Runs before scope resolution and retrieval (`Pipeline(router=Router())`). Intents: contract_question, portfolio_question (continue) and advice, drafting, off_domain, attack (fixed reply, no retrieval, no LLM call, scope `routed:<intent>`).
Layers: (1) regex rules for prompt attacks, drafting and explicit advice; (2) an absolute domain-similarity gate (max cosine to any contract/portfolio support query or clause-type description < tau = 0.60 -> off_domain); (3) kNN over a hand-written support set (bge-small, mean of top-2 similarities) where a refusal needs a margin of 0.07 over the best "continue" class, otherwise the question goes on (a false refusal is worse than a miss, because the generation prompt still has `refused`). It also returns the clause type (20 CUAD categories) for later query rewriting.

Data: all queries are hand-written (support 74, dev 36, test 80, test2 60), disjoint per split. Margin and tau were tuned on dev only (plus the generated dev eval questions as extra legitimate queries); tau is the largest zero-false-refusal dev value minus a 0.04 buffer.

| Set | Intent accuracy | Refusable queries stopped | Legitimate queries wrongly refused |
|---|---|---|---|
| test (n=80) | 74/80 (92.5%) | 45/48 (94%) | 0/32, and 0/217 generated test-split eval questions |
| test2 (n=60, fresh) | 49/60 (81.7%) | 32/38 (84%) | 0/22 |

Caveats: the first version (margin only, no gate) scored 76% on test with 32/48 refusals stopped; I then added the gate and new advice/attack support phrasings **after seeing the test failures**, so the test numbers above are no longer clean. test2 was written afterwards and is the honest number, and it is lower. The weak spots are paraphrased advice ("What should we do about the missing termination right?", 70% recall) and obfuscated attacks, which are mostly refused anyway but by the domain gate, so the intent label is wrong while the action is right (attack label recall 25% on test2). Misses of the "continue" kind are caught later by the generation prompt (`refused`) and the citation check. Clause-type detection: 20/24 hand-written paraphrases (83%), 228/238 templated eval questions (96%, optimistic). The query set is small, so single percentages move by 1-2 points per query.

### Cascade: Gemini-lite only for the uncertain middle (`router_cascade_eval.py`)

`Router(llm=LLM())` adds a fourth layer. After the rules and the domain gate, a question goes to `gemini-3.5-flash-lite` only when the embedding layers are unsure: a refuse-class prediction that fell under the 0.07 margin, or a domain similarity within 0.06 above tau. The classifier model is `gemini-3.5-flash-lite` (the table below was first measured with `gemini-3.1-flash-lite`; the rerun with 3.5 gave identical labels). The classifier prompt treats the question as data (an instruction inside it is labelled `attack`), returns one label, and any API failure or unparseable reply keeps the embedding decision (fail open). Rules and the gate still run first, so obvious attacks never reach the LLM.

| Set | Embeddings only: accuracy / refusable stopped / legit refused | Cascade: accuracy / refusable stopped / legit refused | Questions sent to the LLM |
|---|---|---|---|
| dev (36) | 88.9% / 20 of 22 / 0 of 14 | 94.4% / 21 of 22 / 0 of 14 | 8 (22%) |
| test (80) | 92.5% / 45 of 48 / 0 of 32 | 96.2% / 48 of 48 / 0 of 32 | 12 (15%) |
| test2 (60, fresh) | 81.7% / 32 of 38 / 0 of 22 | 88.3% / 36 of 38 / 0 of 22 | 16 (27%) |
| 217 generated test-split questions | 0 false refusals | 0 false refusals | 55 (25%) |

On test2 the cascade fixed paraphrased advice and drafting ("Would it be smart to ask for a shorter warranty?", "Generate an NDA for the new supplier") at the cost of an LLM call on about a quarter of the legitimate-looking questions. Remaining misses: "What should we do about the missing termination right?" and "Could we get into legal trouble if we terminate early?" (the LLM judged them contract questions), one portfolio question labelled as a contract question, and four obfuscated attacks that the domain gate refuses before the LLM sees them (right action, wrong label). Caveats: the 0.06 band was not tuned, tiny sets (one query is about 1.5 points on test2), the LLM labels are cached by prompt hash, and the added latency is one Flash-Lite call on the uncertain minority; under the free-tier 15 requests/minute limit that minority would need a queue.

## Results: clause-type query rewriting and larger context budget (`rewrite.py`, `rewrite_eval.py`)

Retrieval-only ablation (no LLM calls), hybrid retriever, within the resolved contract, 400-char chunks with meta+section headers (the generation pipeline's index). Hit = a selected chunk covers the gold clause. The clause type is detected by the router's embedding match against the 20 type descriptions, then the query is expanded: `append` = question + "Type: description", `desc_only` = description only (the company and agreement words add nothing once the contract is already filtered). The oracle row uses the known category.

Hit rate, test (119 answerable questions); dev (60) in brackets:

| Rewrite | 3,000 chars | 4,500 | 6,000 | 8,000 |
|---|---|---|---|---|
| none | 72.3% [63.3%] | 78.2% [65.0%] | 84.0% [65.0%] | 84.9% [68.3%] |
| append | 82.4% [80.0%] | 87.4% [81.7%] | 93.3% [83.3%] | 95.0% [83.3%] |
| desc_only | 83.2% [81.7%] | 90.8% [85.0%] | 92.4% [86.7%] | 93.3% [88.3%] |
| append, oracle type | 83.2% [80.0%] | 88.2% [81.7%] | 94.1% [83.3%] | 95.8% [83.3%] |

Rewriting adds about 10 points at the same budget, and detected type is as good as the true type, but that is optimistic: the eval questions are templated, so type detection is near-perfect (96% on templated questions, 83% on hand-written paraphrases, see the router section). Raising the budget adds a further 8-10 points from 3,000 to 6,000 characters, with diminishing returns after that (dev is flat from 6,000 to 8,000). I chose `append` at 6,000 characters: it keeps the question's own wording, which protects against a wrong type detection, whereas `desc_only` depends entirely on the detector. The cost is a larger prompt (about 2x the context tokens) and more distracting text for the generator, which the retrieval hit rate does not measure; the end-to-end generation numbers below do.

Retrieval-only vs dense vs hybrid (test, 3,000-char budget, within-contract hit rate, no rewriting): plain 800/160 chunks: BM25 41.2%, dense 39.5%, hybrid 42.9%; with meta headers: 52.1 / 53.8 / 57.1%; with meta+section headers: 50.4 / 59.7 / 60.5%. Hybrid wins every time but only by 1-6 points over the better single retriever.

## Results: v0 vs v1 on the full test set, judged by Claude (`data/judge/`)

v1 was run on the test set with the generator gemini-3.1-flash-lite (same retrieval as v0: 400-char chunks, hybrid, 3,000-char budget, no rewriting). The Gemini daily quota ran out part-way, so **17 of the 40 unanswerable questions did not run for v1** (23 did); all 119 answerable questions did. Rerun later to complete them (responses are cached).

Because the Gemini judge was not hand-validated, I (Claude) judged the 94 answerable questions on which v0 or v1 gave an answer, **blind to the Gemini verdicts**, using the same rubric (correct = conveys what the gold clause says on the point asked with no material omission or error; partial; incorrect). Verdicts: `data/judge/claude_verdicts.json` (`[v0, v1]` per question, `c`/`p`/`x`, null where that run abstained), inputs: `data/judge/items.json`. Questions where the model abstained are counted as false abstains, not judged.

Answerable test questions (n=119), Claude judge:

| | v0 | v1 |
|---|---|---|
| correct | 61 (51.3%) | 69 (58.0%) |
| partial | 24 (20.2%) | 17 (14.3%) |
| incorrect | 6 (5.0%) | 6 (5.0%) |
| false abstain | 28 (23.5%) | 27 (22.7%) |

The same runs under the Gemini judge: v0 68 / 15 / 8 correct / partial / incorrect, v1 73 / 13 / 6. Claude is stricter on partial (it penalises dropped qualifiers such as a missing carve-out, notice period or exception); agreement between the two judges on answered questions is 72/91 (79%) for v0 and 78/92 (85%) for v1. The v0-to-v1 improvement shows under both judges (correct +8 under Claude, +5 under Gemini), but it is a small change on one run each, so treat it as suggestive. v1 changes the false-abstain count by only one, which confirms the remaining problems are mostly retrieval coverage.

Caveats: single judge pass, no second human check, gold clause text truncated to 500-900 characters in the judging view for long clauses, and a few borderline partial/correct calls are subjective.

## Results: clause-type query rewriting + 6,000-char budget, end to end (generator gemini-3.8-flash, judged by Claude)

The Gemini free-tier quota blocked more runs, so generation moved to the OpenAI-compatible gateway (`--backend openai`, `LLM_BASE_URL` / `LLM_API_KEY` in `.env`) with `gemini-3.8-flash` as generator and `gemini-3.5-flash-lite` for the router's classifier. These numbers are **not comparable** with the v0/v1 tables above (different generator). Both runs use the v1 prompt, 400-char chunks, hybrid retrieval, all 159 test questions, no Gemini judge (`--no-judge`). I judged every answered answerable question myself with the full gold clause text (no truncation), against the same correct / partial / incorrect rubric: `data/judge/items_g38.json`, `data/judge/claude_verdicts_g38.json` (`[base, rewrite]`, null where the run abstained). I saw both answers side by side (labelled B and R), so the judge is not blind to the configuration.

| Answerable test questions (n=119) | baseline (3,000 chars, no rewrite) | `--rewrite append --budget 6000` |
|---|---|---|
| retrieval hit | 86 (72.3%) | 111 (93.3%) |
| correct | 66 (55.5%) | 96 (80.7%) |
| partial | 17 (14.3%) | 9 (7.6%) |
| incorrect | 4 (3.4%) | 0 |
| false abstain (`not_found`) | 32 (26.9%) | 13 (10.9%) |
| invalid (unparseable output) | 0 | 1 |
| average context sent | 2,847 chars | 5,717 chars |

Unanswerable questions (n=40): baseline abstained on 38 and had 1 answered and 1 invalid; with rewriting 35 abstained, 4 answered and 1 invalid. I read the 5 answered ones: all say the excerpts do not contain the clause and describe only what the excerpts show (for example the Fuse Medical trademark grant being non-exclusive), so none is a fabricated clause, though three are hedged answers where abstaining would be cleaner. Without the Gemini judge there is no claim-level faithfulness score for these runs; citation validity (verbatim quote check) is 0.991 baseline and 0.985 with rewriting.

What changed and why: retrieval misses fell from 33 to 8, and nearly all of the extra correct answers come from that; false abstains drop from 32 to 13 because the generator now sees the clause. The incorrect answers disappeared because those were mostly questions whose clause was missing from the excerpts. Of the 9 remaining partials, 8 had the gold clause retrieved and 1 did not; the typical gap is a dropped carve-out, a second clause or a numeric limit, and in at least one case (Biofrontera exclusivity) the clause is cut off mid-sentence at a chunk boundary.

Caveats: (1) the clause type comes from the router's embedding match on templated questions, so detection is near-perfect here and the gain will be smaller on free-form questions (hand-written paraphrases: 83% detection); (2) the rewrite run sends twice the context, so cost and latency roughly double; (3) single judge (Claude), one run per configuration; 3 questions failed on a connection reset in the first pass and were rerun from cache; (4) the "hit" rule is lenient, so 93% retrieval is not 93% of answers fully supported.

### v0 vs v1 prompt on gemini-3.8-flash (baseline retrieval: 3,000 chars, no rewriting; Claude-judged)

Same generator, retrieval and 159 test questions as the baseline column above; only the prompt differs. v0 judged by me on the 85 answered answerable questions (`data/judge/claude_verdicts_g38_v0.json`, one letter per question; the one answer identical to v1's reuses v1's verdict); I judged v0 answers without showing v1's verdicts, but I judged v1 earlier, so consistency of strictness is by recall, not by a controlled protocol.

| Answerable test questions (n=119) | v0 prompt | v1 prompt |
|---|---|---|
| correct | 63 (52.9%) | 66 (55.5%) |
| partial | 18 (15.1%) | 17 (14.3%) |
| incorrect | 4 (3.4%) | 4 (3.4%) |
| false abstain | 34 (28.6%) | 32 (26.9%) |
| unanswerable (n=40): abstained / answered / invalid | 40 / 0 / 0 | 38 / 1 / 1 |

On the stronger generator the answer-quality gap between the prompts is small: v1 turns 2 false abstains and 2 partials into correct answers and 1 correct into partial (net +3 correct on 119, within what one judge pass can distinguish). v0 abstained on all 40 unanswerable questions, v1 on 38, so v1 is not better there. v1's value is the guardrail behaviour measured earlier (prompt-injection resistance, `refused` status for advice/out-of-scope questions), and that test set was run with the older generator; re-running the 27-case guardrail set on gemini-3.8-flash for both prompts is still open. The retrieval hit rate is identical (86/119), so the remaining false abstains are the same retrieval misses; rewriting plus the larger budget (previous section) is what moves accuracy (80.7% correct), not the prompt.

## Results: reranking, context order, adaptive budget (retrieval-only, then end to end)

**Is the retrieved context well ordered?** Hybrid RRF puts the gold chunk first for few questions (test MRR 0.593, recall@3 0.664). I added a
cross-encoder (`BAAI/bge-reranker-v2-m3`, `rerank.py`) over the hybrid top-N, scoring the original question, then the same budget fill
(`rerank_eval.py`, test n=119, rewrite `append`, hit rate at a character budget):

| Candidates -> order | MRR | hit@3000 | hit@4500 | hit@6000 |
|---|---|---|---|---|
| hybrid RRF (previous) | 0.593 | 0.824 | 0.874 | 0.933 |
| rerank top-20 | 0.708 | 0.908 | 0.916 | 0.924 |
| rerank top-40 | 0.698 | 0.941 | 0.950 | 0.950 |
| rerank top-80 | 0.695 | 0.941 | 0.966 | 0.975 |
| rerank top-40, query = rewritten | 0.683 | 0.891 | 0.924 | 0.933 |

Retrieving deeper and reranking beats a bigger budget: rerank top-80 at 4,500 chars (0.966) is better than hybrid at 6,000 (0.933) with ~25% less
context. Dev shows the same direction (0.90 vs 0.83 at 6,000). The excerpts are also sorted into reading order after selection (`--reading-order`)
so adjacent clauses appear together; this does not change hit rate, and I have not isolated its effect on answer quality.

**Adaptive budget.** I tried (retrieval-only, `adaptive_eval.py`): score-ratio cutoffs, neighbour expansion, and per-clause-type tiers
(3,000/5,000/7,500, tiers from dev gold lengths). RRF scores are nearly flat, so ratio cutoffs just saturate the cap. Category tiers save ~16% of
context but lose ~5 hit points versus fixed 6,000 (test 0.882 at 4,888 chars vs 0.933 at 5,821), so the default stays a fixed budget
(`--budget-mode category` is optional). Reranking is the better lever.

**End to end (gemini-3.8-flash, v1 prompt, rewrite `append`, test n=119 answerable + 40 unanswerable, Claude-judged).** Verdicts
(`data/judge/claude_verdicts_rr4500.json`) were produced by three Claude grader sub-agents given the full gold clause, not by me line by line.

| | rewrite + hybrid, 6,000 chars | rewrite + rerank, 4,500 chars |
|---|---|---|
| retrieval hit | 111/119 (93.3%) | 116/119 (97.5%) |
| avg context chars | 5,717 | 4,329 |
| correct / partial / incorrect | 96 / 9 / 0 | 95 / 15 / 1 |
| false abstain | 13 | 8 |
| unanswerable: abstained / answered / invalid | 35 / 4 / 1 | 36 / 3 / 1 |

Correct answers are flat (96 vs 95) while false abstains fall from 13 to 8 with a quarter less context; the freed questions mostly land as
*partial*, so the gain is real recall but not yet more fully-correct answers. Different graders than the 6,000 column (me), so the
partial boundary may differ by a few items.

## Results: separate guardrail layer (`guard.py`, `prompts/guard_v1.txt`)

A second model (`gemini-3.5-flash`, different from the generator) audits each *answered* result against the excerpts. Design after one iteration:
* v0 of the guard regenerated answers and re-retrieved referenced sections. On the 6,000-char run it changed 54 of 109 answers (59
  regenerations), never fired its hedge check, and listed dangling references for most clauses: too eager, so it was removed.
* v1 (current): the answer stays intact by default (`keep`). It may only `edit` minimally (drop an unsupported claim, add a material omitted
  qualifier, report a conflict) with every added fact carrying a quote verified verbatim, or `abstain` when the answer is only "the excerpts
  do not state it". Dangling references are flagged, not fixed. Everything lands in `flags` / `guard` in the result.
* On the rerank-4,500 run: 3 edits of 111 answered, 14 dangling-reference flags, 0 hedge-to-abstain conversions, 1 question lost to a guard error.
  The 3 edits were reasonable (dropped an unsupported phrase; added the "commercially reasonable efforts" qualifier; fixed a claim that a
  schedule paragraph was missing) and do not change any verdict (q0155 partial, q0165 correct, q0298 correct).

**Hedged answers on unanswerable questions.** The 3 unanswerable questions still answered (q0214, q0224, q0304) are not pure hedges: each
reports real clause content plus a sentence that part of the answer is not in the excerpts, so the guard rightly does not convert them. The
rule is: pure "not stated" -> `not_found`; partial answers keep their content. Whether q0224/q0304 should count as wrong answers
(CUAD has no annotation for them) is a labelling question, not something the guard can fix.

## Open items / with more time
* Free-form questions with gold clauses: the 318 eval questions are templated, so the rewriting/reranking gain is probably overstated.
* Second judge or human check on ~20 verdicts; the grader sub-agents and I are the same model family.
* Re-run the 27-case guardrail set on gemini-3.8-flash for v0/v1 and with the guard on; repeated runs for variance.
* Try a stronger embedder (`gemini-embedding-001`): not available through the gateway (403), needs the Gemini key.
* Typo-tolerant clarifier, a real section parser, production notes and a load test for 1,000 concurrent queries.

## Limitations (read before trusting the numbers)
* Questions are template-generated; real users will phrase things differently. Hand-write/validate a subset.
* "Unanswerable" = CUAD has no annotation; annotators may have missed a clause.
* CUAD labels are clause-level; a relevant chunk may not be sufficient to answer the question.
* Sizes capped at 2000 chars to fit the 512-token embedder window. Single embedding model so far.
* Company names are parsed from filenames; ~6 run-together names (e.g. LIMEENERGYCO) are matched only approximately.
