# QA Evaluation Report — DistilBERT on Tech/Entertainment News

## Dataset
~1,000 extractive QA examples drawn from a CNN tech/entertainment news slice of `glnmario/news-qa-summarization`. Every gold answer is a literal substring of its context by construction.

## Model
`distilbert-base-cased-distilled-squad`  
https://huggingface.co/distilbert-base-cased-distilled-squad

## Aggregate Metrics

| Metric | Score |
|--------|-------|
| EM     | 0.34  |
| Token-F1 | 0.46 |

The ~12-point gap between F1 and EM is typical of extractive QA: the model often finds the right content but with slightly different span boundaries (extra/missing words, trailing punctuation, article differences). Most near-misses are partial overlaps, not total misses.

## Failure-Mode Taxonomy

**1. Wrong entity selected ("distractor entity")**  
The model picks a plausible named entity from the context that is not the one the question targets.

| Field | Value |
|-------|-------|
| qid | `NEWS_0181_Q4` |
| question | Who is San Francisco's BART paying? |
| gold | `Tatiana` |
| predicted | `Carole Ward Allen` |

**2. Span boundary over-extension**  
The model anchors on the right passage but includes surrounding tokens, bloating the span and killing EM while partially surviving F1.

| Field | Value |
|-------|-------|
| qid | `NEWS_1003_Q4` |
| question | What does the Facebook plugins collect? |
| gold | `the address of the Web page being visited and the Internet address of the visitor` |
| predicted | `the address of the Web page being visited` |

**3. Question targets implicit/inferential content**  
The gold answer is descriptive or inferential (not a simple surface span), so the model latches onto a nearby literal phrase instead.

| Field | Value |
|-------|-------|
| qid | `NEWS_0836_Q3` |
| question | What is Sicko? |
| gold | `documentary` |
| predicted | `who we put in power` |

## Domain Judgment

**Candidate domain: customer-facing technical documentation (e.g., software support KB)**  
I would not ship this model as-is. At 0.34 EM on a relatively clean news corpus, accuracy is too low for self-service support where a wrong span (e.g., wrong version number, wrong step count) directly misleads users. The model also lacks no-answer support — it always extracts a span, so unanswerable questions silently return a plausible-sounding but wrong string. A fine-tuned version with abstention capability and a human-review fallback would be the minimum bar.
