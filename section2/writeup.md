# Section 2 — Agentic NLP: Writeup

---

## Task 2.1 — Agent Design

### Hard-to-classify examples (one per category)

**Simple — likely to be misclassified as Compound:**
> "I ran to the store and back."
Reason: "and" is a coordinating conjunction, but "back" is not an independent clause — it is an adverbial phrase. The model must check that both sides of the conjunction contain a subject and predicate. Many models see "and" and immediately predict Compound.

**Compound — likely to be misclassified as Simple:**
> "She wuz tired an she stop."
Reason: non-standard spelling of "and" as "an" may not trigger conjunction detection. The model may see "an" as a determiner ("an apple") rather than a coordinating conjunction, collapsing two independent clauses into one Simple classification.

**Complex — likely to be misclassified as Simple:**
> "The boy runned home wen the bell ring."
Reason: "wen" (when) is misspelled. If the model does not recognise "wen" as a subordinating conjunction, it may parse the sentence as two independent fragments joined by proximity and classify the whole as Simple.

**Compound-Complex — likely to be misclassified as Complex:**
> "I go school evry day becaus I want learn and she go too."
Reason: "becaus" (because) correctly triggers Complex detection, but the second independent clause ("and she go too") may be absorbed into the first clause rather than counted as a second independent clause, causing the model to miss the Compound component.

**Incomplete — likely to be misclassified as Simple:**
> "Because I woke up early."
Reason: the fragment has a subject ("I") and a predicate ("woke up"), so surface-level clause detection returns a complete clause. The model must recognise that "Because" makes the entire clause subordinate — it cannot stand alone. This is the most common error mode (7 of 17 gold Incomplete sentences misclassified as Simple in the evaluation data).

---

### Embedded Sentence Agent examples

**Example 1 — Embedded sentence found:**

Input: `"becaus I go Home and"`

Expected pipeline output:
```json
{
  "original_text": "becaus I go Home and",
  "classifier_label": "Incomplete",
  "embedded_found": true,
  "embedded_text": "I go Home",
  "embedded_label": "Simple",
  "final_label": "Simple",
  "original_flag": "Incomplete",
  "agent_path": ["classifier_agent", "embedded_sentence_agent"]
}
```

**Example 2 — No embedded sentence found:**

Input: `"Running quickly through"`

Expected pipeline output:
```json
{
  "original_text": "Running quickly through",
  "classifier_label": "Incomplete",
  "embedded_found": false,
  "embedded_text": null,
  "embedded_label": null,
  "final_label": "Incomplete",
  "original_flag": "Incomplete",
  "agent_path": ["classifier_agent", "embedded_sentence_agent"]
}
```
Reason: no span within "Running quickly through" contains both a subject and a predicate. "Running" is a present participle with no subject; "through" is a preposition with no object. No recoverable complete clause exists.

---

## Task 2.2 — Pipeline Implementation Notes

### Framework choice: hand-rolled async orchestrator

LangGraph and LangChain agents were considered but rejected. The routing logic is fully deterministic — Classifier Agent always runs first; Embedded Agent runs if and only if the result is `Incomplete`. A graph framework adds dependency overhead without benefit when routing is specified in code, not inferred dynamically. The hand-rolled orchestrator is simpler, easier to test, and has no framework version dependency.

### How routing is enforced

The orchestrator (`SentenceClassifier.process_batch`) receives the Classifier Agent's response, checks `result.final_label == "Incomplete"` in Python, and calls `_resolve_incomplete()` only for those sentences. The Embedded Agent is never accessible from any other code path. This is enforced in the orchestrator, not the prompt.

### Extending to a third specialist agent

Add a `resolve_<type>(sentence)` method following the same pattern as `_resolve_incomplete`. In `process_batch`, add an `elif result.final_label == "<trigger_label>"` branch that calls the new method and updates `agent_path`. No changes to existing agents required — the orchestrator is the single point of routing control.

---

## Task 2.3 — Error Analysis

### 1. Where the most mistakes occur

The largest error is 18 Compound/Complex sentences predicted as Simple (18 out of 83 gold Compound/Complex = 22% miss rate). The linguistic drivers:

- **Short coordinating conjunctions misread as particles**: "and", "but", "so" in handwritten or non-standard text are sometimes tokenised incorrectly, causing the second independent clause to be absorbed into the first.
- **Simple/Compound-Complex boundary**: 12 Simple sentences predicted as Compound/Complex. Long Simple sentences with multiple comma-separated phrases (e.g., "I went to the store, bought milk, and came home") superficially resemble Compound sentences because they contain conjunctions — but the conjunctions join phrases, not independent clauses.

### 2. Fixing Incomplete → Simple misclassification

**Proposed change:** Add explicit prompt instruction: *"A sentence that begins with a subordinating conjunction (because, although, when, if, since, while, after, before, that, which, who — or common misspellings thereof: becaus, wen, becuz, altho) is always Incomplete unless it is preceded by an independent clause."*

**Trade-off:** This increases recall on Incomplete (fewer missed fragments) but risks increasing false positives — Simple sentences that genuinely start with these words after a prior clause boundary may be misclassified as Incomplete, requiring an unnecessary Embedded Agent call. This is acceptable because the Embedded Agent will then correctly classify the embedded complete clause.

### 3. Additional confusion matrix column

Add a **"Embedded Agent invoked"** boolean column (True/False) for every sentence. This makes visible whether the Embedded Agent's reclassification changed the outcome vs. the Classifier Agent's initial Incomplete label — specifically how often the agent correctly upgrades Incomplete to a valid type vs. returns Incomplete unchanged. Without this column, the matrix cannot distinguish between routing paths.

### 4. Production threshold for Incomplete

**Minimum: Precision ≥ 0.80, Recall ≥ 0.75.**

Recall matters more: missed Incomplete sentences are silently labelled Simple or Compound, which corrupts downstream analysis of fragments (the primary motivation for flagging them). Low recall means real fragments propagate to classification as complete sentences. Low precision means unnecessary Embedded Agent calls — a cost in latency and API usage, but not a correctness problem, since the Embedded Agent either correctly reclassifies or returns Incomplete. The 0.80 precision floor prevents excessive false-positive routing from degrading throughput beyond acceptable limits at 500 images/hour.
