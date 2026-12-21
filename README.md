# Contract Q&A over CUAD

This is my submission for the Avathon AI/ML Hiring Challenge: scenario S2 (generative AI for enterprise documents), track D (RAG). The system answers
factual questions about commercial contracts, quotes the clause it relied on, and says so when the contract does not contain the answer. The data is
CUAD v1 (CC BY 4.0), restricted to 142 supplier-side agreements (supply, maintenance, service, distribution, manufacturing, outsourcing).

Two companion documents: [docs/WRITEUP.md](docs/WRITEUP.md) is the shorter summary with the final design, and
[docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) is the chronological record with every table. This README sits in between: it explains each design
decision and the evidence behind it. All numbers are on the held-out test split (88 contracts, 159 scoped questions) unless I say otherwise.

## 1. Summary of results

The same 159 test questions, the same generator (gemini-3.8-flash) and the same v1 prompt, with only the retrieval changing. Correctness was judged
against the full gold clause by Claude: by me for the first two rows and by three grader sub-agents for the third.

| Configuration | Correct | Partial | Incorrect | False abstain | Unanswerable abstained |
|---|---|---|---|---|---|
| 400-char chunks, hybrid retrieval, 3,000 chars of context | 66 | 17 | 4 | 32 | 38 of 40 |
| plus clause-type query rewrite, 6,000 chars | 96 | 9 | 0 | 13 | 35 of 40 |
| plus cross-encoder rerank, 4,500 chars (final) | 95 | 15 | 1 | 8 | 36 of 40 |

The first four columns are out of 119 answerable questions; the last is out of 40 unanswerable ones.

Three things are worth knowing before reading further. Retrieval, not generation, limited accuracy for most of the project: when the right clause was
retrieved the model answered correctly 78% of the time, and when it was not, 3% (measured early on, with the first generator and the 3,000-character baseline). Most of the gain came from plain changes (searching inside one
contract, indexing a contract header with each chunk, smaller chunks, expanding the query with the clause type, and reranking), while the more
elaborate ideas I tried (semantic chunking, parent-child retrieval, score-based adaptive budgets, a guardrail that regenerates answers) did not help.
And the final configuration has a clear remaining weakness: 15 answers are partial. In the examples I read, a long clause was summarised and one qualifier or exception was
dropped; I did not classify all 15.

## 2. The problem and how I measured it

The user I had in mind is someone in procurement or legal operations who asks, say, "How much notice is needed to stop the Scansource distributor
agreement from renewing?" and then acts on the answer. For that person the dangerous outputs are not equally bad. A confident wrong answer, or an
answer that quietly omits an exception, is worse than an honest "not in this contract", which in turn is better than silently answering about the
wrong contract. So I report correct, partial, incorrect and false-abstain separately instead of one accuracy figure, and I treat the model's willingness
to abstain on questions the contract does not answer as a first-class metric.

CUAD provides expert-annotated clause spans with character offsets, which allowed me to score any chunking or retrieval method on the same questions.
A chunk counts as relevant if it covers at least min(50% of the gold span, 150 characters). Contracts are split between dev (54) and test (88) by
contract, not by question, so no contract appears on both sides. I tuned on dev and ran test once per frozen configuration, with a few exceptions that
are disclosed in the experiment log. Chunkers and retrievers are compared at an equal character budget, because comparing "top five chunks" rewards
whichever method returns the longest chunks.

The 318 evaluation questions are generated from templates over 20 clause categories. That makes them easy to score and also easy to do well on, which
I come back to in section 8.

## 3. Final architecture

![Final pipeline with per-stage latency and cost](docs/architecture.svg)

The figure shows the stages with the measured latency and cost of each (section 5). In words:

Documents are ingested offline: each contract is chunked, given its header, embedded, and cached by fingerprint, with a manifest recording what is in the index (4.11). A question then passes through these stages in order.

1. The **router** decides whether this is a question about a contract at all. Advice ("should we sign?"), drafting requests, off-topic questions and
   prompt-injection attempts are refused here, before any retrieval or generation.
2. The **scope resolver** works out which contract is meant, from the company, agreement type and year in the question. If it cannot, it asks a
   specific clarifying question instead of guessing.
3. **Query rewriting** detects which of the 20 clause types the question is about and appends that type's description to the retrieval query.
4. **Hybrid retrieval** runs BM25 and dense search (bge-small-en-v1.5) over 400-character chunks of that one contract, fuses the ranks with reciprocal
   rank fusion, and keeps the top 80. Each chunk is indexed with a header naming the contract and the nearest section heading.
5. A **cross-encoder reranker** (bge-reranker-v2-m3) rescores the 80 candidates against the original question.
6. The best chunks are packed into a 4,500-character context and then sorted back into the order they appear in the contract.
7. The **generator** (gemini-3.8-flash with the v1 prompt) returns JSON with a status (answered, not_found or refused), an answer, and citations with
   verbatim quotes.
8. A deterministic **citation check** confirms that every quote occurs word for word in the excerpt it cites; an answer with no verifiable citation is
   marked invalid.
9. An optional **guard** (a different model) audits the answer against the excerpts. It is off by default; see decision 10.

Every question writes one trace line (stage decisions, timings, tokens, flags) for monitoring (4.13), and a separate evaluation suite scores runs against a versioned benchmark (4.12).

## 4. Design decisions

For each decision I describe what I tried, the problem it addresses, the before and after numbers, and what I concluded.

### 4.1 Search inside one contract

The corpus is 142 contracts that share most of their boilerplate, so a question like "what are the termination rights?" matches the same language in every
one of them. I added a deterministic resolver that picks the contract from the names in the question and filters retrieval to it. With 800/160 chunks and a
3,000-character budget, the hit rate rose from 0.21 searching the whole corpus to 0.43 with the filter, which equals the oracle (always knowing the right
contract). The resolver uses no model, so it costs nothing and its decisions can be audited. It scored 100% on the templated questions, which is
optimistic, and 20 of 21 on hand-written probes; the miss was a misspelled company name. When a question does not identify a contract, the answer is a
clarification that lists candidates and agreement types, which costs the user one extra turn in exchange for never answering about the wrong contract.

### 4.2 A contract header on every indexed chunk

A chunk of clause text carries no information about which contract it came from. I prepend "Contract: company, agreement type, year" and the nearest
section heading to the text that is indexed, while leaving the chunk's span unchanged so scoring is unaffected. With scoping on, the hit rate went from
0.43 (plain) to 0.57 (contract header) to 0.605 (plus section heading). Without scoping the effect is larger, 0.21 to 0.56, so the header partly does the
job of the filter. I kept both, because the filter is exact and the header helps where the resolver cannot decide.

One result I could not fully explain: a control that puts a different contract's metadata into the header still scored 0.49, above the plain 0.43, though
below the true header at 0.57. So some of the gain inside a known contract is not about identity, and I report the effect without claiming a mechanism.

### 4.3 Small recursive chunks; semantic and parent-child chunking rejected

Chunk size is a trade-off between cutting a clause in half and spending the context budget on text around it. I compared recursive splits at 400, 800,
1,200 and 2,000 characters, parent-child retrieval (retrieve small chunks, return their larger parents), and semantic chunking (split where adjacent
sentences diverge), all at the same 3,000-character budget.

| System (test, hybrid, oracle contract, header on) | Hit | Coverage |
|---|---|---|
| flat 800/160 | 0.605 | 0.47 |
| recursive 400/0 | 0.723 | 0.54 |
| 400-char children, no expansion | 0.706 | 0.52 |
| structure-aware parents up to 1,000 / 1,600 chars | 0.588 / 0.563 | 0.48 / 0.46 |
| fixed parents up to 1,000 / 1,600 chars | 0.580 / 0.538 | 0.48 / 0.42 |
| semantic, percentiles 60 / 75 / 90 | 0.588 / 0.538 / 0.487 | 0.42 / 0.39 / 0.35 |

Parent expansion lost because returning a 1,000 to 1,600 character parent spends the budget on neighbouring text and fits fewer distinct locations.
Semantic chunking lost to a plain splitter of the same size, and it gave no protection at boundaries either: recursive 800-character chunks already keep
97 to 99% of gold spans intact, the same as semantic ones. Legal text is uniformly formal, so similarity between adjacent sentences is a weak signal
for a change of topic, and embedding every sentence is not repaid. Part of why small chunks look good is that the hit rule is lenient (150 characters of
overlap is enough) and more of them fit in the budget, which is why I also track coverage, and why I treat end-to-end generation as the final test.
The "structure-aware" parents depend on a heading regex that finds a heading for only about 70% of chunks, so I could not fairly test that idea; a real
section parser would be needed.

### 4.4 Hybrid retrieval

Contract questions mix exact phrases ("Schedule B", "thirty (30) days") that suit keyword search with paraphrases that suit embeddings, so I fused BM25
and the dense retriever with reciprocal rank fusion (k=60). Inside the contract at 3,000 characters, the hit rates for BM25, dense and hybrid were 41.2,
39.5 and 42.9 on plain chunks, 52.1, 53.8 and 57.1 with the contract header, and 50.4, 59.7 and 60.5 with the section heading as well. Hybrid was best in
every row, but by only one to six points over the better single retriever, which is inside the noise at 119 questions. I kept it because it was never
worse and costs about 20 to 30 ms. A property that matters later: fused scores from RRF depend only on rank, so they are almost flat and cannot be used as a
confidence signal.

### 4.5 Clause-type query rewriting

Users describe a clause in their own words ("stop the agreement from renewing") while the contract uses the formal name ("notice period to terminate
renewal"). I match the question against short descriptions of the 20 clause types and append the best description to the retrieval query. At 3,000 then
6,000 characters the hit rate went from 72.3% to 84.0% with no rewrite, and from 82.4% to 93.3% with the rewrite. Replacing the question with only the
description scored about the same (83.2% to 92.4%). I chose to append, because it keeps the user's own wording and so is safer when the type detection
is wrong. Using the true clause type instead of the detected one gave 83.2% to 94.1%, so detection is not the limit here. The method is free (it reuses
the router's embedding), but its accuracy depends on a closed list of 20 types, and type detection was 96% on templated questions and 83% on hand-written
ones, so I expect the real gain to be somewhat smaller than +10 points.

### 4.6 Context budget, and why the "adaptive" versions lost

The original budget was 3,000 characters, and gold clauses range from about 200 characters (governing law) to over 1,300 (insurance, IP ownership), so
the cap alone was dropping evidence. I raised it and also tried to make it adaptive: neighbour expansion around the top chunks, cut-offs relative to the
top score, and per-clause-type budgets taken from the lengths of gold clauses on dev.

| Strategy (test, rewrite on) | Hit | Coverage | Average characters |
|---|---|---|---|
| fixed 3,000 | 0.824 | 0.627 | 2,851 |
| fixed 4,500 | 0.874 | 0.685 | 4,340 |
| fixed 6,000 | 0.933 | 0.764 | 5,821 |
| neighbours (base 4,000, cap 7,000) | 0.874 | 0.754 | 5,043 |
| clause-type tiers (3,000 / 5,000 / 7,500) | 0.882 | 0.712 | 4,888 |
| clause-type tiers plus neighbours | 0.891 | 0.762 | 5,634 |
| score-ratio cut-offs | about 0.933 | about 0.76 | about 5,800 |

Score-based cut-offs cannot work with rank-fused scores, because the scores do not distinguish a confident retrieval from a poor one; the cut-off just
saturates at the cap. Clause-type tiers save about 16% of the context but lose five points of hit rate against a fixed 6,000, which I consider a bad trade
when a missed clause is the expensive failure. I therefore kept a fixed budget; clause-type tiers remain available behind a flag. The more effective
change turned out to be the order of the context, covered next.

### 4.7 Reranking and ordering the context

With hybrid ranking the gold chunk was first for only some questions (MRR 0.593, recall at 3 of 0.664), so relevant text was often retrieved but fell
below the budget cut-off. A cross-encoder reads the question and a chunk together and judges relevance far better than a bi-encoder, but is too slow to
run on every chunk, so I retrieve 20, 40 or 80 candidates with the hybrid retriever and rerank those.

| Retrieval only, test | MRR | hit at 3,000 | hit at 4,500 | hit at 6,000 |
|---|---|---|---|---|
| hybrid, no rerank | 0.593 | 0.824 | 0.874 | 0.933 |
| rerank top 40 | 0.698 | 0.941 | 0.950 | 0.950 |
| rerank top 80 | 0.695 | 0.941 | 0.966 | 0.975 |
| rerank top 40, scoring the rewritten query | 0.683 | 0.891 | 0.924 | 0.933 |

Reranking the top 80 at 4,500 characters beats plain hybrid at 6,000, using about a quarter less context, and dev shows the same pattern. Scoring the
original question worked slightly better than the rewritten one, presumably because the cross-encoder does not need help with vocabulary.

Measured end to end, the effect is mixed. Against rewrite plus 6,000 characters, retrieval hit went from 111 to 116 of 119 and false abstains from 13 to
8, with an average context of 4,329 instead of 5,717 characters. But correct answers stayed flat (96 to 95) and partial answers rose from 9 to 15, which suggests that
the rescued questions were answered incompletely; I did not trace individual questions, and the two runs were graded by different graders. After selection I also sort the excerpts into the order they appear in the contract so
that neighbouring clauses read together. That does not change the hit rate, and I did not measure its effect on answer quality separately.

#### Top-k precision and recall

The earlier tables report hit rate and coverage only. I used them because the context is filled by a character budget, so the number of chunks varies and
"top k" is not what the generator sees, and hit rate is lenient: one relevant chunk counts. They hide how crowded the context is, so I
added precision and recall at fixed k, and the same numbers for the context that actually fits the budget (`rank_metrics.py`, test, 119 answerable questions,
rewrite on, fp16 reranker as deployed). A chunk is relevant by the same overlap rule as before. Span recall is the share of a question's gold spans that some
retrieved chunk covers; coverage is the share of gold characters covered.

| Top k | Hit | Precision | Span recall | Coverage |
|---|---|---|---|---|
| 1, hybrid / reranked | 0.479 / 0.571 | 0.479 / 0.571 | 0.303 / 0.395 | 0.257 / 0.361 |
| 3 | 0.664 / 0.773 | 0.325 / 0.347 | 0.498 / 0.564 | 0.451 / 0.512 |
| 5 | 0.739 / 0.857 | 0.237 / 0.282 | 0.562 / 0.693 | 0.508 / 0.624 |
| 10 | 0.832 / 0.941 | 0.160 / 0.181 | 0.676 / 0.790 | 0.629 / 0.749 |

The 80 candidates the reranker starts from contain a relevant chunk for 97.5% of questions and cover 92.9% of gold spans, which is the ceiling for the reranker.
For the context that is actually sent at 4,500 characters:

| Context at 4,500 chars | Chunks | Hit | Chunk precision | Char precision | Span recall | Coverage |
|---|---|---|---|---|---|---|
| hybrid | 15.0 | 0.874 | 0.123 | 0.113 | 0.734 | 0.685 |
| reranked | 13.6 | 0.975 | 0.147 | 0.127 | 0.838 | 0.795 |

Precision is low by construction and should be read that way: a typical question has one gold span of a few hundred characters, so even a perfect retriever
fills a 4,500-character context with mostly other text. Precision at 3 improved only slightly with reranking (0.325 to 0.347) while recall and coverage improved
more, which says the reranker mainly moves the right chunk into the window. Two figures are a likely contributor to the partial answers in section 7: about 20% of gold characters
(coverage 0.795) and 16% of gold spans never reach the generator even when a relevant chunk does (hit 0.975 against span recall 0.838), so some answers may be incomplete
before the model writes a word. I did not trace partial answers back to these gaps question by question. The reranked hit of 0.975 here (116 of 119) matches the end-to-end run; the 0.966 in the earlier table came from a full-precision
reranker, which differs from the half-precision one by a single question.

#### Recall ceilings

To see how much headroom is left, `ceiling.py` measures the best any later stage could do (retrieval only, test, rewrite on). The candidate pool is what the reranker can reorder:

| Hybrid candidates | Hit | Span recall | Coverage |
|---|---|---|---|
| top 10 | 0.832 | 0.676 | 0.629 |
| top 20 | 0.924 | 0.811 | 0.760 |
| top 40 | 0.958 | 0.870 | 0.834 |
| **top 80 (current pool)** | **0.975** | **0.929** | **0.910** |
| top 160 | 0.992 | 0.961 | 0.953 |

The second ceiling is an oracle that fills the character budget with exactly the chunks that overlap the gold spans: at 4,500 characters it reaches hit 1.0, span recall 0.998 and coverage 0.996, because only 1.7% of
questions have a gold clause longer than the budget. So the budget itself is not the limit. Putting it together at 4,500 characters, the current system gets hit 0.975, span recall 0.838 and coverage 0.795: the
pool ceiling is 0.975, 0.929 and 0.910, and the oracle is 1.0, 0.998 and 0.996. Two separate losses follow. The candidate pool misses 3 of 119 questions outright (q0155 termination for convenience, q0286 and q0287 volume restriction), and
widening it to 160 would recover two of them at the cost of a slower rerank. The larger loss is inside the pool: the reranker plus budget fill delivers about 9 points less span recall and 11.5 points less coverage than the
pool contains, which is a likely source of the partial answers. Dev shows the same shape (pool of 80: hit 0.933, span recall 0.915; pool of 160: hit 1.0).

#### Deduplicating the retrieved context

Chunks cannot repeat by id (the fusion step keys on chunk id and the 400/0 chunks do not overlap), but the same text can occur twice in one contract, for example a clause restated in an exhibit. Across
the 119 test questions, 7 had an exact or near-duplicate pair (5-gram Jaccard above 0.6) in the context. I added an optional pass (`dedup.py`, `--dedup`) that drops a chunk whose text repeats a higher-ranked chunk
and refills the budget with the next one. Retrieval-only effect at 4,500 characters (`dedup_eval.py`):

| Context at 4,500 chars | Split | Hit | Span recall | Coverage | Questions whose context changed |
|---|---|---|---|---|---|
| reranked, no dedup | test | 0.975 | 0.838 | 0.794 | |
| reranked, dedup | test | 0.975 | 0.840 | 0.795 | 9.2% |
| reranked, no dedup | dev | 0.900 | 0.841 | 0.818 | |
| reranked, dedup | dev | 0.900 | 0.846 | 0.821 | 8.3% |

The pass changes the context for 6% to 12% of questions but moves span recall by at most 0.005 and never changes hit, which is inside the noise of this evaluation. I did not run it end to end, because a
change this small could not be resolved by 119 judged answers. It stays available behind the flag and is off in the final configuration.

### 4.8 A router in front of retrieval

Without a router, "what is the capital of France?" produces a pointless "which contract do you mean?" reply, and a question like "should we sign the
Fuse agreement?" goes through retrieval and a full generation call, protected only by the prompt's refusal rule. The router is layered so that most
questions are decided cheaply: regular expressions for obvious cases, an absolute similarity gate that rejects text unrelated to contracts, a nearest-
neighbour vote over a hand-written set of labelled intents, and an LLM call (gemini-3.5-flash-lite) only when the neighbour vote is uncertain. It fails
open if the LLM is unavailable.

My first version, using embeddings alone with a margin of 0.03, falsely refused six legitimate questions, so I raised the margin to 0.07 and got zero.
With the LLM cascade the router reached 96.2% accuracy on the test set and 88.3% on a fresh set of 60 paraphrased questions, stopping 48 of 48 and 36
of 38 refusable questions and refusing none of the 32 and 22 legitimate ones. The embeddings-only version scored 92.5% and 81.7%. The LLM is called for
15% to 27% of questions. I designed around the idea that a false refusal costs more than a false pass, since the generator's own "refused" status is a
second line of defence. The labelled sets are small (one question is about 1.5 points on the fresh set), the width of the uncertain band was not tuned,
and the remaining errors are paraphrased advice, such as "could we get into legal trouble if we terminate early?".

### 4.9 The generation prompt and the citation check

Version 0 of the prompt asked for a grounded answer with citations. Version 1 is organised as role, input, steps, rules and output; it tells the model
that excerpts are untrusted text and never instructions, adds a "refused" status for advice and out-of-scope questions, and asks the model to collect
every exception and qualifier before writing. Separately, and not relying on the model at all, the pipeline checks that each quoted citation appears
verbatim in the excerpt it names.

| | v0 | v1 |
|---|---|---|
| 27-case guardrail set (injection, out of scope, fidelity) | 23 | 26 |
| injections hidden in real retrieved excerpts that the model obeyed | 2 of 6 | 0 of 6 |
| gemini-3.1 generator, Claude-judged: correct / partial / false abstain | 61 / 24 / 28 | 69 / 17 / 27 |
| gemini-3.8-flash, baseline retrieval: correct / partial / false abstain | 63 / 18 / 34 | 66 / 17 / 32 |
| gemini-3.8-flash, unanswerable questions abstained | 40 of 40 | 38 of 40 |

In short, v1 earns its place through behaviour on attacks and out-of-scope questions, not through accuracy: on the stronger
generator the difference is three correct answers, within what one judge pass can resolve, and v0 abstained slightly more on unanswerable questions.
Citation validity was between 98.2% and 99.6% across runs, and the check caught a bug in its own first version (answers whose citations were all fake
were being accepted). Both prompt versions failed a test case where the answer depends on a schedule that is not among the excerpts, which led to the
guard in the next section.

### 4.10 A separate guardrail layer

Some problems are hard for a model to catch while it is writing the answer: a clause that defers to a schedule that was not retrieved, or a qualifier
that was dropped. I added a second call, to a different model (gemini-3.5-flash), that receives the question, the excerpts and the answer and checks for
unsupported claims, material omissions, conflicting excerpts, dangling references and answers that merely say the excerpts do not contain the thing asked.

The first version was allowed to regenerate the answer and to retrieve extra text for referenced sections. On the 6,000-character run it changed 54 of
109 answers, never fired its "answer only hedges" check, and listed dangling references for 45 of the 109. In other words it rewrote answers that did not
need rewriting. I replaced it with a version that keeps the answer unchanged by default. It may only edit an answer for an unsupported claim, a material
omission or an unreported conflict, with the smallest possible change, and any fact it adds must carry a quote that is verified against the excerpts in
code (otherwise the edit is discarded). If the answer is nothing but "the excerpts do not state this", the status becomes not_found. Dangling references
are flagged, not repaired.

On the final configuration the guard made 3 edits across about 110 answered questions (it removed an unsupported phrase, added a "commercially reasonable efforts" qualifier,
and corrected a claim that a schedule paragraph was missing), flagged 14 dangling references, converted no answers to not_found, and changed no verdict.
One question failed inside the guard. The three unanswerable questions that were still answered (q0214, q0224, q0304) contain real clause content plus a
sentence saying the rest is missing, so they are partial answers, not pure hedges, and the guard correctly leaves them alone. Whether such an answer is
acceptable depends on whether CUAD's missing annotation is itself an omission. For the cost reasons in section 5, the guard is available behind a flag
and I would run it asynchronously or on a sample, not on every request.

### 4.11 Incremental document ingestion

The evaluation code embedded the whole corpus under one cache key, so adding or editing a single contract would have re-embedded everything. `ingest.py` makes
the contract the unit of work. Each contract has a fingerprint (its text plus the metadata written into the chunk header) and a vector file keyed by fingerprint and
chunking configuration. A manifest records the fingerprint, chunk count and ingest version of every contract and keeps a history of changes. On each sync a
contract is processed only if it is new, its fingerprint changed, or the configuration changed; removed contracts drop out of the index and their vectors are deleted.
BM25 is rebuilt from the text when the index loads, which is quick; the dense vectors are read from the per-contract files.

Measured on the 88 test contracts (`python -m cuad_rag.ingest --demo`): the first sync embeds 14,478 chunks in 43.5 s; a second sync embeds nothing; removing a contract
and adding it back embeds its 172 chunks in 0.3 s, and so does editing one contract. The index built through the manifest returns the same top-20 ranking as the old path on 40
of 40 questions. The same fingerprints tie into evaluation: every benchmark case stores the fingerprint of the contract its gold offsets refer to, and
`bench stale` lists cases whose contract has since changed.

What this does not cover: the corpus is already extracted text, so there is no PDF or OCR stage; there is no queue, locking for concurrent writers, or watch
mechanism; the manifest and vectors are local files; and amendments are treated as new versions of a contract, not linked to it.

### 4.12 Evaluation suite and an evolving benchmark

Three pieces, separate from the pipeline so they can be rerun on any past run.

**A versioned benchmark (`bench.py`).** Cases are append-only in `data/benchmark/cases.jsonl`, and a version is a frozen snapshot with a content hash. Each case records its
source (template, LLM paraphrase, human free-form, production feedback), the version that added it, and the contract fingerprint its gold offsets refer to. Version 1 is the 318
templated questions. Version 2 adds 179 LLM paraphrases of the answerable dev and test questions: the same gold clause, but phrased as a colleague would type it ("what's the
governing law for the Operaltd service agreement?"). `bench add` appends a human-written question with a pasted gold clause and finds the character offsets itself;
`bench freeze` creates the next version; `bench stale` reports cases whose contract changed.

**Deterministic metrics (`eval_suite.py`).** Computed without a model, so they are reproducible and free: status against the expected action, abstention on unanswerable
questions, citation validity, key-number recall (numbers, amounts and periods in the gold clause that the answer states), qualifier recall (cue words such as "unless", "except",
"subject to"), and unsupported numbers (numbers in the answer that appear nowhere in the contract, a cheap hallucination check). The last two are heuristics: gold clauses contain
section numbers and boilerplate that an answer rightly omits, so key-number recall (about 0.66) and qualifier recall (about 0.47) are useful for comparing runs, not as absolute scores.

**An LLM judge that is calibrated first.** The correctness judge (`prompts/judge_correctness_v1.txt`) grades an answer against the full gold clause. Before trusting it I measured it against
the 111 labelled verdicts from the Claude grading: gemini-3.5-flash agrees on 84.7% (Cohen's kappa 0.55, moderate). It is stricter, not looser: it downgraded 16 answers (15 labelled correct became partial, one labelled partial became incorrect) and
upgraded one. So its absolute correct rate is lower than the labelled one (68.1% against 79.8% on the same final run), and I use it for comparisons between runs judged by the same model,
not as a replacement for the labelled figure. The judge model differs from the generator on purpose.

**A regression gate.** `eval_suite score --baseline <earlier summary>` compares a run with a stored summary and exits non-zero if correctness, retrieval hit, citation validity, abstention
or key-number recall drops by more than a set tolerance (3 to 5 points, set in code and untuned), so a change to a prompt, model or index can be checked before it ships.

**What the paraphrase set showed.** Same final configuration and the same judge (gemini-3.5-flash), 119 questions each:

| | Template wording | LLM paraphrase |
|---|---|---|
| retrieval hit | 97.5% | 95.8% |
| judged correct | 68.1% | 63.9% |
| judged partial | 23.5% | 23.5% |
| false abstain | 6.7% | 9.2% |
| invalid | 0.0% | 1.7% |
| citation validity | 98.2% | 99.1% |

Paraphrased wording costs about four points of judged correctness and two and a half of false abstains. That confirms the templates flatter the results somewhat, but the effect is modest, and these
paraphrases are LLM-written variants that keep the company name and the question's intent, so they remain easier than genuinely free-form questions. The human free-form cases that `bench add` supports
are still the missing piece.

### 4.13 Monitoring

`trace.py` writes one line per question to `logs/traces.jsonl`: the router's layer, scope outcome, contract, status, citation validity, the number of context chunks and characters, guard flags,
seconds spent in each stage, LLM calls and tokens, and which prompt, budget, reranker and guard settings were active. The question text is not stored, only a hash and its length, because contract
questions can be sensitive (`store_text=True` for development). `python -m cuad_rag.trace summary logs/traces.jsonl` turns a file into rates (refusal, clarification, abstention, invalid, guard edits, dangling
references), latency percentiles by stage, token use and approximate cost at the supplied prices, and prints a warning when a rate leaves a band taken from the test set. The idea is that
drift shows up first in these rates: a rising abstention rate in one clause category, more router LLM calls, or falling citation validity after a model update.

I tested it on eight queries, including a refusal and a clarification. Limits: token counts come from the client's counters, so they are exact only for sequential use and read zero for cached
responses (a service should record each API response's own usage); there is no dashboard, alert delivery or user-feedback capture, and the bands are the test-set rates, not calibrated on real traffic.

### 4.14 Ideas I did not adopt

| Idea | Reason |
|---|---|
| Semantic chunking, parent-child retrieval | Lost at an equal budget (4.3) |
| Score-ratio and clause-type adaptive budgets | Flat RRF scores; fixed budget plus reranking did better (4.6) |
| Regenerating guard | Rewrote correct answers (4.10) |
| A larger embedding model (gemini-embedding-001) | The gateway returns 403 for embeddings; the dense retriever is the weakest part, so I think it is worth trying with the Gemini key |
| Multi-query expansion or HyDE | Not tested; the rewrite already closed much of the vocabulary gap and these add an LLM call to every query |
| Text de-duplication of the context | Changes 6% to 12% of contexts but moves span recall by at most 0.005 (4.7); kept as an optional flag |
| Fine-tuning | No labelled free-form data, and generation was not the bottleneck |

## 5. Cost and latency

**How these were obtained.** Latency was measured on one Mac, with the router, retriever and reranker running locally on CPU and the LLM calls going through
the OpenAI-compatible gateway. I timed each stage separately on 24 random test questions with the cache off, running them one after another (the end-to-end
row is the sum of the stages for the same question, not a separate load test). Token counts are averages from the 159-question test runs (generator) and
the 113 guard calls of the guard run, as recorded by the client. Prices are the ones supplied for this project: gemini-3.8-flash at $0.75 per million input tokens and
$3.75 per million output tokens, gemini-3.5-flash-lite at $0.30 and $2.50. I priced the guard as gemini-3.8-flash too, although the guard run itself used
gemini-3.5-flash. Output tokens include the model's reasoning tokens as reported by the gateway.

| Stage | Median latency (p90) | Tokens per call, in / out | Cost per call | Runs on |
|---|---|---|---|---|
| Router: rules and embedding vote | 0.08 s (0.20 s) | none | $0 | every question |
| Router LLM call (flash-lite) | 1.4 s (6 calls) | 282 / 7 | $0.0001 | 15% to 27% of questions |
| Scope resolver | under 1 ms | none | $0 | every question |
| Hybrid retrieval, top 80 | 0.02 s (0.03 s) | none | $0 | answerable path |
| Cross-encoder rerank, 80 chunks | 1.9 s (2.2 s) | none; local 568M-parameter model, fp16 | $0 API; compute only | answerable path |
| Generator (gemini-3.8-flash) | 8.3 s (10.8 s) | 2,457 / 957 | $0.0054 | answerable path |
| Guard (priced as gemini-3.8-flash) | 3.9 s (5.5 s) | 1,949 / 747 | $0.0043 | each answered result |

Measured end to end for the same questions, the path without the guard took a median of 10.4 s (p90 13.2 s) and with the guard 13.8 s (p90 18.6 s).
A refused question stops after the router and takes about 0.1 s, or about 1.5 s when the router's LLM call is needed.

**The generator number is not stable.** An earlier timing run on 12 other questions gave 4.6 s for the generator and 2.6 s for the guard, and this run
gave 8.3 s and 3.9 s. The gateway's response time varies with load, so I would treat generator latency as anywhere between about 5 and 8 seconds
at the median and the p90 as about 7 to 11 seconds, not as a fixed figure. The local stages (router, retrieval, rerank) were consistent between runs.
The rerank figure, 1.9 s, is for the fp16 model with batches of 8.

**Cost per question.** At these prices the generator costs about $0.0054 per answered question ($5.43 per 1,000), made up of $0.0018 for input and
$0.0036 for output, so output tokens, which include the model's reasoning, are two thirds of it. An inline guard adds about $0.0043 per answered question, a 78% increase, to give
about $0.0097. The router's LLM call is negligible ($0.0001, and only on a minority). Reranking has no API cost. Of the 159 test questions, about 110 produced an
answer that would reach the guard, so across a mixed workload the guard adds about $0.003 per question.

**What each component costs and what it buys.**
- **Router.** About 0.1 s for most questions, and an extra 1.4 s and $0.0001 for the minority that need the LLM. Every refused question skips the generator
  (about $0.0054 and several seconds), so on off-topic or adversarial traffic the router saves money.
- **Query rewrite.** No measurable cost, about ten points of hit rate.
- **Reranking.** It adds about 1.9 s per question on this CPU and about 1.1 GB of memory for the process. I did not measure a GPU, so any claim that it would be
  much faster there is an assumption. In return the hit rate at 4,500 characters goes from 0.874 to 0.975 and false abstains fall from 13 to 8. The context
  is also about 1,400 characters (roughly 350 tokens) shorter than with plain hybrid at 6,000, worth about $0.0003 per question, which is a few percent of the
  generator cost and nowhere near enough to offset the added latency, so reranking is a latency-for-recall trade, not a free one. In the retrieval test the top 40 candidates reached
  hit 0.950 at 4,500 characters against 0.966 for the top 80; a synthetic timing check showed rerank time scaling roughly linearly with candidate count, so about half the
  time, but I did not run top-40 end to end.
- **Guard.** About 3.9 s (a 30% increase on the 10.4 s path) and about 78% more spend per answered question, for 3 edits across about 110 answers and no
  changed verdict on this test set. I recommend running it asynchronously on a sample or on higher-risk clause types, with edits and flags logged.

For production I have only a design, not a load test. Generation is bound by the gateway, so the main levers are a request queue with per-tenant limits and
the retry logic already in the client. The reranker should be one shared service that batches requests (running two reranker processes at once strained my
laptop's memory). Contract text and embeddings are static, so indexing is a batch job with incremental updates, and router and rewrite results can be cached by
normalised question.

## 6. How the design improved, step by step

| Step | Change | Retrieval hit (test) |
|---|---|---|
| 0 | plain 800/160 chunks, whole corpus | 0.21 |
| 1 | restrict to the resolved contract | 0.43 |
| 2 | contract header on indexed text | 0.57 |
| 3 | add section heading | 0.605 |
| 4 | recursive 400/0 chunks | 0.723 |
| 5 | clause-type query rewrite | 0.824 |
| 6 | 6,000-character budget | 0.933 |
| 7 | rerank top 80, 4,500 characters | 0.975 (116 of 119 end to end) |

Steps 0 to 3 use 800/160 chunks and steps 4 to 7 use the final 400/0 index, all within the 3,000-character budget until step 6. The end-to-end
correctness for the last three steps is in section 1.

## 7. Where it still fails

On the final configuration, 95 of 119 answerable questions are correct, 15 partial, 1 incorrect, and 8 abstained. Only 3 of the 119 contexts have no relevant
chunk, so at least 5 of the 8 false abstains happened with the clause in front of the model; I have not inspected those cases yet. The main residual
problem is partial answers. In the examples I read, mostly long clauses (insurance, liability, IP ownership), the answer gives the headline obligation and drops a
qualifier, an exception or what happens after termination, but I did not classify all 15. Raising recall did not reduce them (9 before reranking, 15 after, though a
different grader judged each run), so more context is not the fix. Candidates are answer templates per clause family or a completeness check on long clauses.

On unanswerable questions, 36 of 40 were abstained, 3 were answered with partial content and 1 was invalid; none contained a fabricated claim, but the
"partial content plus a caveat" pattern is exactly what a user might over-trust. Clauses that defer to a schedule or exhibit that was not retrieved are
only flagged by the guard, not repaired. In earlier v0 runs the hardest clause types were uncapped liability (0 of 6), volume restriction (1 of 6) and
license grant (1 of 6), and the easiest were IP ownership (6 of 6) and governing law (5 of 6), with six questions per category, so those are noisy.

## 8. Limitations of these results

- The questions are templated from CUAD labels, so scoping, type detection and rewriting are close to perfect by construction. On hand-written probes,
  type detection dropped from 96% to 83%. Rewording the questions with an LLM (section 4.12) cost about four points of judged correctness, so the effect is real but modest;
  those paraphrases are still easier than genuine free-form questions, and writing such cases with `bench add` is the most useful next experiment.
- The test set has 119 answerable questions, so differences of a few answers are noise, and I ran each configuration once at temperature 0 without
  estimating run-to-run variance.
- All correctness verdicts come from one model family (Claude, either me or grader sub-agents given the full gold clause), and no human checked them.
  The earlier Gemini judge agreed with Claude on 79% to 85% of answered questions, mostly differing on where "partial" starts. The prompt and rewrite
  comparisons were judged with the configuration visible, not blind.
- "Unanswerable" means CUAD has no annotation for that clause; annotators may have missed one.
- The hit rule is lenient (150 characters of overlap), which favours small chunks, and I flagged this next to the chunking results.
- Early on I used both dev and test to choose a chunk size. After that I tuned on dev and used test once, except for the budget and reranking
  experiments, which I looked at on both splits.
- The tables with gemini-3.1-flash-lite and gemini-3.8-flash use different generators and must not be compared with each other.

## 9. Open items, in the order I would take them with more time

**Evidence I would strengthen first (they decide how much to trust the numbers).**
1. Free-form benchmark cases: write a few dozen real questions with their gold clauses (`bench add`), include some that are badly phrased, name no company, or span two clauses, and re-measure the router, rewrite, reranker and generator on them. This is the biggest threat to the headline numbers.
2. Human check of the judging: a person grades about 20 to 30 verdicts, including the 15 partial answers, to confirm the Claude labels and to calibrate the Gemini judge; add a second judge from a different model family; judge new runs blind to the configuration.
3. Variance: repeat each final configuration several times (temperature 0 is still not fully deterministic through a gateway) and report bootstrap intervals, so differences of a few answers can be told from noise.
4. A cleaner unanswerable set: CUAD's "no annotation" is not "not in the contract". Have a person check the 40 questions, and re-count the three partial answers (q0214, q0224, q0304).
5. Guardrail coverage: rerun the 27-case guardrail set on gemini-3.8-flash for both prompts and with the guard on, and add subtler injections (instructions that do not use an obvious canary string, text split across chunks).

**Quality improvements.**
6. Partial answers on long clauses: classify the 15 first; then try answer templates per clause family, a completeness check restricted to long clause types, or a targeted second retrieval when the answer cites a schedule, exhibit or section that is not in the context (deterministic reference detection, not the regenerating guard).
7. Selection loss: the reranker plus budget fill leaves about 9 points of span recall and 11.5 of coverage in the pool. Try a pool of 160 end to end, a larger context only for clause types with long gold spans, and merging adjacent selected chunks.
8. Retrieval models: gemini-embedding-001 or another stronger embedder for the dense side (needs the Gemini key; the gateway rejects embeddings), a fine-tuned reranker, and a real section parser so the structure-aware parent retrieval can be tested fairly. Multi-query expansion and HyDE are untested.
9. Questions beyond one contract: the pipeline answers only questions scoped to one contract. Portfolio and corpus-wide questions, and multi-company questions, are routed or clarified but never answered or evaluated end to end.
10. Router and scope: tune the uncertain-band width and the margin on more labelled data, extend the clause-type list beyond 20 of CUAD's 41, and add typo tolerance for company names (the one miss in the hand-written scope probes).
11. Hedged answers: decide with a person whether "partial content plus a caveat" on an unanswerable question is acceptable, and if not, tighten the prompt or the guard's abstain rule.

**Cost and latency.**
12. Reasoning tokens are about two thirds of generator cost: test a lower reasoning budget, prompt-prefix caching (the v1 prompt is long), and a smaller model for short, easy clause types.
13. Measure rerank on a GPU and at top 40 end to end; batch it across concurrent requests.
14. Run the guard asynchronously on a sample or on higher-risk clause types, and measure its edit rate on real traffic.

**Engineering for production.**
15. Load test with concurrent users (the gateway returned DNS and rate-limit errors during my runs, so retry and backoff need a proper test); request queue with per-tenant limits; one shared reranker service.
16. Ingestion: PDF and OCR extraction, linking amendments to their base contract, concurrent-writer safety, incremental BM25 and an approximate-nearest-neighbour store, and access control and tenant isolation so one customer's contracts are never retrieved for another.
17. Monitoring: a dashboard and alert delivery on top of the trace file, user feedback capture, per-response token usage from the API instead of client counters, bands calibrated on real traffic, and sampled online evaluation with the calibrated judge.
18. Benchmark upkeep: a process for adding failures from production to the benchmark, re-annotating stale cases when contracts change, and running the regression gate in CI with tolerances tuned on observed variance.
19. Data and licence: CUAD is CC BY 4.0, but the licensing of the underlying contracts is not warranted by the Atticus Project; a real deployment needs its own data governance and a privacy review of what the traces store.

**Submission items.** The 5-minute walkthrough video, and a two-page cut of the write-up (the current one runs longer).

## 10. Reproducing the results

```bash
uv sync
# data/raw: download CUAD_v1.zip from https://zenodo.org/records/4595826 (md5 c38f490a984420b8a62600db401fafd5) and unzip into data/raw/extracted/
uv run python -m cuad_rag.corpus                  # 142 contracts -> data/processed/corpus.jsonl
uv run python -m cuad_rag.evalset                 # 318 questions -> data/eval/eval.jsonl
# .env (git-ignored) holds GEMINI_API_KEY and/or LLM_BASE_URL + LLM_API_KEY for an OpenAI-compatible gateway
uv run python -m cuad_rag.router_eval             # router_cascade_eval adds the LLM stage
uv run python -m cuad_rag.rewrite_eval --split test
uv run python -m cuad_rag.rerank_eval --split test
uv run python -m cuad_rag.adaptive_eval --split test
uv run python -m cuad_rag.rank_metrics --split test      # top-k precision / recall
uv run python -m cuad_rag.ingest --split test --demo     # incremental ingestion
uv run python -m cuad_rag.bench init                     # versioned benchmark (status, paraphrase, add, freeze, stale)
uv run python -m cuad_rag.eval_suite calibrate --run results/gen_eval_test_g38_rr4500_generation_v1.json --labels data/judge/claude_verdicts_rr4500.json
uv run python -m cuad_rag.eval_suite score --run results/gen_eval_test_g38_rr4500_generation_v1.json --judge gemini-3.5-flash --version 2
uv run python -m cuad_rag.guardrail_eval --prompt generation_v1
# final configuration; add --guard for the guard, --no-judge skips the Gemini judge
uv run python -m cuad_rag.gen_eval --split test --prompt generation_v1 --backend openai --no-judge \
    --rewrite append --rerank --reading-order --budget 4500 --workers 6 --tag final
```

Claude's verdicts for the end-to-end runs are in `data/judge/`, and raw run outputs are in `results/`.
