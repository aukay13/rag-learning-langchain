# RAG — Concepts

Quick-revision notes. Concepts and examples only; no code, commands or logs.

---

## 1. RAG is a pipeline of swappable parts

**chunk → embed → store → retrieve → prompt → generate**

Each stage is independent and replaceable. That's the main idea — every design question
becomes a question about one stage, not the whole system.

Any stage can run locally or remotely. A common setup: chunk locally, call a hosted
embedding API, store vectors in your own database, call a hosted model to generate. Only
individual strings cross the network; the corpus stays yours.

**One asymmetry to remember:**

- The **generation model swaps freely** — no migration.
- The **embedding model does not**. Vectors from different models are incomparable, so
  changing it means re-embedding everything (and usually a schema change, since
  dimensions differ).

Swapping the generator changes who writes the summary. Swapping the embedder changes the
language the whole library is catalogued in.

---

## 2. Questions and answers don't look alike

Retrieval embedding models usually distinguish text being *stored* from text being
*asked* — via a prefix or a parameter, depending on the model.

Why: "What transport does the server use?" shares almost no words with a sentence saying
it uses stdio. Asymmetric embedding maps a question near its answer anyway.

Whatever convention you use at index time must match at query time. A mismatch is
silent — nothing errors, retrieval just gets worse.

---

## 3. Chunking: two goals in tension

1. **Semantic coherence** — a chunk should be about one thing.
2. **Size limits** — it must fit the embedding model and the prompt budget.

Best handled as two passes: split on structure first (headings), then enforce size. A
good size-splitter is *recursive* — it tries paragraph breaks, then lines, then
sentences, and only falls to cruder cuts when a finer one won't fit.

**Useful diagnostic:** compare the chunk count after each pass.

- Count after pass 1 = genuinely distinct sections.
- The *increase* in pass 2 = chunks split purely for being too long.

A big gap is a warning. A section cut mid-explanation leaves two halves that each match
questions weakly — setup without conclusion, conclusion without context. Neither wins
decisively, and retrieval starts looking like a coin flip.

**Overlap** (chunks sharing a tail/head) softens this but doesn't fix it. It costs
storage and embedding time proportional to the overlap.

---

## 4. Chunks carry metadata, not just text

Store text *and* a metadata dict — source document, section headings, position. It
persists with the vector and comes back on retrieval, which buys you:

- citing where an answer came from
- filtering retrieval to part of the corpus before searching
- debugging which region of the corpus is winning

Storing only "text + vector" throws this away.

---

## 5. Indexing should be re-runnable

Re-running an index script shouldn't duplicate the corpus. Two options:

- **Delete then rebuild** — simple, but there's a window where the store is empty.
- **Stable, deterministic IDs** — derive each ID from source + position, so re-runs
  update rows in place.

Stable IDs are usually better. **Catch:** if the corpus shrinks or chunk boundaries
shift, stale rows survive under IDs nothing regenerates. Upsert never deletes.

---

## 6. The noise floor

Retrieval always returns k results. It has no concept of "nothing matches" — ask about
something the corpus never covers and it still returns the k least-unrelated chunks.

Compare a query you know succeeds against one you know fails. The same generic chunks
usually appear in both, at similar distances. That's the **noise floor** — passages
generic enough to be weakly similar to everything and strongly similar to nothing.
Overviews, summaries and tables of contents play this role.

**A real hit sits clearly below the floor.** If nothing breaks away from it, the answer
wasn't retrieved — no matter what rank 1 says. A rank-1 score sitting inside the noise
band isn't a weak answer; it's no answer, and the ordering is near-arbitrary.

Watch for **distractors** too: a chunk can win on surface features — merely mentioning a
filename — over the chunk that actually explains the concept.

---

## 7. The relevance gate

Once you know the floor, put a threshold between retrieval and generation:

- **Gate** — if nothing clears the threshold, skip the model entirely and return a fixed
  "no information" response.
- **Filter** — drop each individual chunk above the threshold and build context from
  survivors only. Over-fetch, then filter.

**Why this beats prompting.** Telling a model to say "I don't know" is a request it may
not honour, especially at small sizes. A threshold is deterministic. Don't ask the model
to be honest about missing information — structure the system so it never gets the
chance to be dishonest.

It's also far faster: refusing without a model call costs milliseconds.

---

## 8. More context is not better context

A correct chunk surrounded by irrelevant ones can still produce a wrong answer. If most
of the supplied context is noise, a model — especially a small one — tends to conclude
the answer isn't there and refuses. The clearest symptom is a refusal that *restates the
correct fact while denying it*.

Trimming context to only the chunks that clear the threshold can flip the same question,
on the same model and corpus, from refusal to correct answer — and cuts generation time,
since prefill scales with input length.

**Caveat worth keeping:** this effect is hard to reproduce cleanly. Sampling temperature,
exact chunk wording and prompt formatting all move the result. Before concluding "the
context was too noisy", pin temperature to 0 and change one variable at a time.
Retrieval precision is still the right goal — but a single before/after run is weak
evidence.

---

## 9. Two failure modes, diagnosed separately

- **Retrieval failure** — nothing breaks below the noise floor. No prompt tweak or bigger
  model helps. Fix chunking, the embedding model, or the retrieval strategy.
- **Generation failure** — the right chunk *was* in the prompt and the model still missed
  it. Fix context volume, ordering, prompt wording, or model size.

Always print the retrieved chunks before blaming the model. Both modes can appear in one
system on different questions.

At small model sizes, the same question on the same context can succeed one run and fail
the next. Treat a single correct answer as weak evidence; get determinism from the parts
you control.

---

## 10. LangChain vs LangGraph

**LangChain** is a component library, wired into *chains* — linear pipelines that run
start to finish.

**LangGraph** is a control-flow library — a graph of nodes with **cycles, branching and
persistent state**.

The difference shows when a stage produces bad output. A chain is a straight line:
retrieve → generate → done. If retrieval fails, nothing downstream notices. A graph can
loop: retrieve → grade whether the chunks answer the question → if not, rewrite the
query and retrieve again → only then generate. That's *self-corrective RAG*, and a chain
can't express it.

They compose — graph nodes typically call chain components.

---

## 11. What a framework does and doesn't give you

**A shared interface guarantees signatures, not behaviour.** "Give me strings, get
vectors" says nothing about whether the wrapper applies the model's documented
conventions. To check, embed the same string bare and decorated — identical vectors mean
the wrapper is doing it for you.

**What you embed isn't always what you store.** The embedding input and the text shown to
the generator are two different things. Convenience methods assume they're the same;
when they aren't, drop to the lower-level call. This generalizes to anything that helps
retrieval but pollutes generation.

**Where frameworks earn their keep:** storage and indexing — no schema design, no
batching loop, no insert handling.

**Where they roughly break even:** retrieval and generation, once you account for the
workarounds needed when you do something the abstraction didn't anticipate.

**Costs:** a large dependency tree you didn't choose, frequent reorganization (pin your
versions), and schema decisions that still exist but are no longer visible when you need
to debug.

**Speed is rarely the framework.** If a framework version runs dramatically faster on
identical hardware and data, look for something pathological in the original — usually
per-call connection setup or repeated model loading.

---

## 12. Testing your pipeline

**The canary.** Plant a distinctive invented fact in the corpus that the model can't know
from training, then ask about it. Run it twice — with retrieval, and with retrieval
disabled. Correct with, honest "I don't know" without. That contrast is the proof your
system is genuinely grounded rather than answering from prior knowledge.

Keep the canary intact when rebuilding under a different implementation; it stays a valid
control.

**Isolate stages.** Test retrieval without generation. Test generation by handing chunks
to the model directly. A wrong end-to-end answer tells you nothing about which half broke.

---

## Open questions

- Does a stronger embedding model widen the gap between hits and the noise floor?
- Do fewer size-forced splits help more than a better embedder?
- How much of the observed generation variance is just sampling temperature?
