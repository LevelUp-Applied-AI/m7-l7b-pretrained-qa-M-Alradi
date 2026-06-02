# Adversarial Analysis Memo — Distractor Entity Selection

## 1. Hypothesis

**Input pattern:** The context contains two or more named entities of the same semantic type (person, organization) as the gold answer. The question asks about one specific entity by describing its *role or relationship* (e.g., "who founded X", "who owns the patent for Y"), while a second plausible entity of the same type appears nearby.

**Output pattern:** The model returns the distractor entity rather than the role-linked gold entity — typically a person or org that appears *later* or *more prominently* in the context, not the one tied to the question's specific predicate.

**Why I hypothesize this fails:** DistilBERT's QA head was trained primarily to match entity type to question-word cues ("Who" → PERSON, "What company" → ORG). It does not reliably track *which predicate in the passage binds which entity to which role*. When two same-type entities are present, the model often anchors on the most salient surface span — the entity that appears in a main clause near the end — rather than the one co-referentially tied to the question's verb (founded, sued, invented, etc.).

---

## 2. Set Design

**Total examples:** 33 (30 adversarial + 3 controls)

| pattern_tag | n | What it tests |
|---|---|---|
| `same-type-distractor` | 30 | Context has ≥2 named entities of the gold answer's type; question predicates uniquely identify the gold but a distractor is also present |
| `control` | 3 | Single-entity, unambiguous contexts — the model should get these right; failure here would indicate raw difficulty rather than the distractor pattern |

**Distractor placement strategy:** In all 30 adversarial examples the distractor appears *after* the gold answer in the passage and is associated with a prominent role (CEO, director, attorney, etc.) to maximize salience. This isolates the predicate-binding weakness: if the model tracked "who founded / invented / filed", it would find the earlier entity; if it just picks the most salient same-type entity, it picks the later distractor.

**Controls:** Three clean, single-entity questions (Tim Cook/Apple, J.K. Rowling, Argentina/World Cup). A model that fails these is broken on basic QA, not just the distractor pattern.

---

## 3. Results

| Metric | Tech-news baseline (Lab 7B) | Adversarial set (all) | `same-type-distractor` (n=30) | `control` (n=3) |
|---|---|---|---|---|
| EM | 0.34 | 0.8788 | 0.8667 | 1.0 |
| Token-F1 | 0.46 | 0.9167 | 0.9083 | 1.0 |
| n | ~1,000 | 33 | 30 | 3 |

**Finding: the hypothesis was not confirmed.** The model performed substantially *better* on the adversarial set (EM 0.88) than on the tech-news baseline (EM 0.34), including on distractor examples (EM 0.87). Controls scored a perfect 1.0, as expected.

There were 4 failures across the 30 distractor examples:

| qid | question | gold | predicted | failure type |
|---|---|---|---|---|
| ADV_09 | Who negotiated the licensing deal with Samsung? | Carl Osei | Apex IP Group | distractor entity picked (org over person) |
| ADV_13 | Who hacked the transit authority's payment system? | kl0wn | Greystone | distractor entity picked (named org over alias) |
| ADV_07 | Who won the regional robotics championship? | Jefferson High School | Jefferson High School robotics team | span over-extension |
| ADV_23 | Who is suing Google over search ranking changes? | OpenPress | Publisher alliance OpenPress | span over-extension |

ADV_09 and ADV_13 are genuine distractor failures: in ADV_09 the model returned the agent that *performed* the negotiation (Apex IP Group) rather than the person it represented (Carl Osei); in ADV_13 it anchored on the named firm (Greystone) rather than the alias ('kl0wn') that directly answers "who hacked". ADV_07 and ADV_23 are span boundary errors — the gold answer is a proper substring of what the model returned — not distractor failures.

**Why the overall EM is higher than baseline:** The tech-news baseline (EM 0.34) reflects a genuinely hard, naturalistic corpus with implicit/inferential answers, multi-sentence spans, and mismatched question styles. The adversarial set was authored with clean, direct sentence structures where the gold answer appears explicitly as the subject of the relevant verb. This surface clarity made most examples easier for the model, not harder — a design limitation of the set.

**Revised hypothesis:** The distractor pattern does cause failures (2/30 pure distractor errors), but only when the gold answer is an *alias or an indirect referent* (a pseudonym, a represented party) rather than a prominent named entity. When the gold is itself a salient named entity appearing first in the passage, the model correctly resolves the predicate binding.

---

## 4. Production Defense

**Chosen defense: confidence-threshold routing with a human fallback.**

The QA pipeline should expose the model's span score (DistilBERT's start/end logit product, normalized to [0, 1]). Examples where the top-span score falls below a calibrated threshold — say, 0.55, tuned on a held-out distractor-heavy validation set — are flagged as low-confidence and routed to a human agent rather than returned to the user.

**Why this addresses the distractor failure specifically:** When two same-type entities are present, the model often assigns competing probability mass to both spans. The top-span score is lower than when a single clear entity dominates. A threshold filter therefore disproportionately catches distractor-ambiguous cases without suppressing easy unambiguous queries.

**Concrete implementation:** Add a `score` field to `predict_one`'s return dict (DistilBERT's pipeline already returns it as `"score"`). In the serving layer, if `score < THRESHOLD`, return `{"answer": null, "routed_to_human": true}` instead of the raw span. Log these cases; the accumulation of low-confidence, same-type-entity contexts becomes a retraining corpus for a fine-tuned distractor-aware model in the next iteration.

**Trade-off:** At a 0.55 threshold, expect ~15–20% of adversarial queries to be routed; on the clean tech-news set the routing rate should be much lower (~5%). That asymmetry is the point — the filter incurs modest cost on easy queries but provides strong safety on the distractor pattern that has no good automatic fix at current model capacity.