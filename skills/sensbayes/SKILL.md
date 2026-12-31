---
name: sensbayes
description: Route sensory experiments to sensBayes in Python or R and explain discrimination, ordered-category ratings, ranking, historical borrowing, and study-planning results to applied scientists.
---

# Sensory analysis with sensBayes

Ask what the assessors saw, what response they gave, whether they repeated the task, and what difference would change a decision. Confirm which counts belong to which response before coding. Use examples with invented counts until the study data are available.

## Match the experiment to the protocol

Use `discrim_bayes` with the same `method` strings in Python and R. For forced choice, `correct` counts correct answers and `total` counts trials. Supply integers with `0 <= correct <= total` and a positive total.

| What the assessor did | Method | Python arguments | R arguments |
| --- | --- | --- | --- |
| Chose which of two has more of an attribute | `twoafc` | `correct, total` | `correct, total` |
| Chose which of three has more of an attribute | `threeafc` | `correct, total` | `correct, total` |
| Matched one of two samples to a reference | `duotrio` | `correct, total` | `correct, total` |
| Picked the odd sample of three | `triangle` | `correct, total` | `correct, total` |
| Sorted four into two matching pairs | `tetrad` | `correct, total` | `correct, total` |
| Sorted six into two matching groups of three | `hexad` | `correct, total` | `correct, total` |
| Called each sample A or Not-A | `anota` | `hits, n_a, false_alarms, n_not_a` | Same names, or `x1, n1, x2, n2` |
| Called each pair same or different | `samediff` | `data=[ss, ds, sd, dd]` or named counts below | `data=c(ss, ds, sd, dd)` |
| Chose A, no preference, or B | `twoac` | `data=[n_a, n_no_pref, n_b]` | `data=c(n_a, n_no_pref, n_b)` |
| Rated products on an ordered or JAR/relative scale | `ratings_mle`, `ratings_bayes`, `hierarchical_ratings_bayes` | `counts` or `data` / `product, rating`, `scale_type` | `counts` or `data` / `product, rating`, `scale_type` |
| Ordered every product in a presented set | `ranking_bayes` and `ranking_mle` | `rankings, counts, order` | `rankings, counts, order` |

An A-not-A false alarm is an A response to a Not-A sample. In same-different, the response comes first. The named counts in vector order in Python and R are `nsamesame, ndiffsame, nsamediff, ndiffdiff`.

In 2-AC, keep the order A, no preference, B. Positive d-prime favors B. The default `HalfNormal(1.5)` (`prior_half_normal(1.5)` in R) excludes A-favoring effects. Use `dprime_prior=Normal(0, 1.5)` in Python or `dprime_prior=prior_normal(0, 1.5)` in R to allow preference in either direction. Under a signed prior, `prob_similar` gives the directional probability P(d' < delta). For practical similarity report P(|d'| < delta), and for a meaningful difference report P(|d'| > delta). The signed `interpret()` summary reports both.

Use Tier 1 for unreplicated discrimination and for aggregate rankings of two or three products with equal dependency. Repeated discrimination by the same assessor calls for a panelist model if dependence matters, which is supported for forced choice. Use subject-level ranking for repeated ranking blocks when subject variation matters. Use the public [single-fetch reference](https://aigorahub.github.io/sensBayes/llms-full.txt) for exact call signatures and Tier 2 settings.

For equal-covariance Tetrad, Triangle, Duo-Trio, and Same-Different, use
`dim=2` or `dim=3` to check sensitivity to the assumed sensory dimension.
Multidimensional Tetrad minimizes summed squared distances, equivalently
maximizing pair-centroid separation. Summed unsquared Euclidean distances and
closest-pair-first can select other pairings. Ennis et al. (1998) is the
univariate unspecified Tetrad reference, where the two summed rules coincide.
A single product pair cannot identify dimension and d-prime. Use the same dimension for the analysis,
historical borrowing, conflict checks, and assurance where supported.

## Explain the result

Ask how small a difference matters before fitting. State the agreed `delta` and report both posterior chances at that threshold. For signed priors, use the two-sided interpretation above. Explain d-prime as a standardized sensory difference. Explain a 95% highest-density interval as a range containing 95% of the fitted posterior, concentrated where the posterior is highest. For a hierarchical discrimination fit, the default summary is for population-median d-prime across assessors.

Report both posterior probabilities and the classical exact results where the forced-choice comparison applies. State the test assumptions. A nonsignificant difference p-value leaves parity unresolved. If the sampling design is uncertain, or neither posterior chance reaches the decision threshold, report the result as inconclusive. Keep credible intervals separate from frequentist confidence intervals. An interval crossing the action standard leaves both practical outcomes plausible.

Use historical borrowing only for internal R&D decisions. Borrowed evidence must never stand alone for regulatory claim substantiation. Check product, panel, and protocol comparability, then report conflict and prior effective sample size. Retain a fit using the new study alone. For a mixed-protocol history, compute prior effective size for the protocol of the planned test.

Pair aggregate `ranking_bayes` with `ranking_mle` on the same human data. If the MLE fails, state the status. With `soft_pmfs`, always run the human-only case at weight zero and at least one positive weight. Report what changes. Keep soft forecasts out of trial counts, and describe weighted likelihoods as pseudo-likelihoods. Free dependency requires a common block size of at least three, and suppresses the omnibus equal-location p-value.

Pair `ratings_bayes` with `ratings_mle` on standard ordered scales and JAR/relative scales (`scale_type="jar"` or `"relative"`). For JAR/relative scales, use odd `K >= 3` categories, pass `n_categories` or `categories` on long data, and leave `reference` unset so the middle category anchors ideal/reference at 0 with difference variance 2. Use `ratings_bayes` when MLE reports separation or boundary collapse, use `hierarchical_ratings_bayes` when repeated subjects vary in scale usage, and compare `soft_pmfs` against human-only ratings (`weight=0`).

For every Tier 2 fit, inspect R-hat, bulk and tail effective sample sizes, and divergences before interpreting estimates. Investigate R-hat above 1.01, bulk or tail ESS below 100 per chain, or any divergence. When diagnostics are unavailable, say so.

## Recipes

Examples use invented data. The action standards and prior choices belong to these examples.

### Single difference test

The exact difference test uses guessing as the null value. The exact similarity test uses the action standard.

```python
from scipy.stats import binom

from sensbayes import discrim_bayes
from sensbayes.surrogates import psi

fit = discrim_bayes(18, 30, method="triangle")
delta = 1.0
print(fit.interpret(delta=delta))
print("Difference p-value", binom.sf(17, 30, psi(0, "triangle")))
print("Similarity p-value", binom.cdf(18, 30, psi(delta, "triangle")))
```

```r
library(sensBayes)

fit <- discrim_bayes(18, 30, method = "triangle")
delta <- 1
cat(interpret(fit, delta = delta), "\n")
pbinom(17, 30, psi(0, "triangle"), lower.tail = FALSE)
pbinom(18, 30, psi(delta, "triangle"))
```

### Parity after reformulation

Use the smallest meaningful difference as the cutoff. Use the similarity test to address the reformulation question.

```python
from scipy.stats import binom

from sensbayes import discrim_bayes
from sensbayes.surrogates import psi

fit = discrim_bayes(9, 30, method="triangle")
delta = 1.0
print(fit.interpret(delta=delta))
print("Difference p-value", binom.sf(8, 30, psi(0, "triangle")))
print("Similarity p-value", binom.cdf(9, 30, psi(delta, "triangle")))
```

```r
library(sensBayes)

fit <- discrim_bayes(9, 30, method = "triangle")
delta <- 1
cat(interpret(fit, delta = delta), "\n")
pbinom(8, 30, psi(0, "triangle"), lower.tail = FALSE)
pbinom(9, 30, psi(delta, "triangle"))
```

### A criterion test

Of 20 A samples, 16 were called A. Of 20 Not-A samples, five were called A. Report the posterior with its response criterion. The examples above use a forced-choice reference distribution.

```python
from sensbayes import discrim_bayes

fit = discrim_bayes(method="anota", hits=16, n_a=20, false_alarms=5, n_not_a=20)
print(fit.interpret(delta=1.0))
print(fit.summary())
```

```r
library(sensBayes)

fit <- discrim_bayes(method = "anota", hits = 16, n_a = 20,
                     false_alarms = 5, n_not_a = 20)
cat(interpret(fit, delta = 1), "\n")
summary(fit)
```

### Borrowing from comparable past studies

Inspect any mixture approximation warning. Review the conflict result and prior size before using the historical fit for a decision.

```python
from sensbayes import discrim_bayes, prior_from_history

past = [(k, 30) for k in (17, 19, 18, 20, 18)]
history = prior_from_history(past, "tetrad", max_components=4, l1_tol=0.02)
print(history.interpret())
print(history.evaluate_conflict(16, 31).interpret())
print(discrim_bayes(16, 31, method="tetrad").interpret(delta=1.0))
print(discrim_bayes(16, 31, method="tetrad", dprime_prior=history.prior).interpret(delta=1.0))
```

```r
library(sensBayes)

past <- data.frame(correct = c(17, 19, 18, 20, 18), total = 30)
history <- prior_from_history(past, method = "tetrad", max_components = 4L, l1_tol = .02)
cat(interpret(history), "\n")
cat(interpret(prior_conflict(history, 16, 31)), "\n")
cat(interpret(discrim_bayes(16, 31, method = "tetrad"), delta = 1), "\n")
borrowed <- discrim_bayes(16, 31, method = "tetrad", dprime_prior = history$prior)
cat(interpret(borrowed, delta = 1), "\n")
```

### Plan sample size with assurance

Assume a Tetrad test with true d-prime 1.5. The rule calls a meaningful difference when the posterior chance above 0.5 reaches 95%. Aim to make that call in at least 80% of future studies. Review the false-call risk when true d-prime equals the action standard.

```python
from sensbayes import assurance

plan = assurance(method="tetrad", design_prior=1.5, delta=0.5, target_assurance=0.8)
print(plan.interpret())
```

In R, `sensBayes::run_app()` opens on Compare. Select Sample size for interactive assurance, exact power, and boundary risk. In a script, the fixed-design assurance scan below sums the binomial probabilities of the counts that meet the Bayesian rule. Both scripts stop at the first crossing. The dashboard also checks whether the target holds through the end of the scan.

```r
library(sensBayes)

for (n in 10:60) {
  counts <- 0:n
  eligible <- vapply(counts, function(k) {
    fit <- discrim_bayes(k, n, method = "tetrad")
    prob_different(fit, delta = .5) >= .95
  }, logical(1))
  chance <- sum(dbinom(counts[eligible], n, psi(1.5, "tetrad")))
  if (chance >= .8) {
    risk <- sum(dbinom(counts[eligible], n, psi(.5, "tetrad")))
    print(c(trials = n, assurance = chance, boundary_risk = risk))
    break
  }
}
if (chance < .8) message("The target was not reached in this scan.")
```

### Compare ratings on standard and JAR scales

```python
from sensbayes import ratings_bayes, ratings_mle

counts = [[2, 4, 3, 5, 8, 5, 7], [4, 5, 3, 2, 3, 1, 3]]
print(ratings_mle(counts, products=["Ref", "Test"], delta=0.5).interpret())
print(ratings_bayes(counts, products=["Ref", "Test"], delta=0.5).interpret())
print(ratings_mle([10, 15, 20, 25, 18], scale_type="jar", delta=0.5).ideal_proportions)
```

```r
library(sensBayes)

counts <- matrix(c(2, 4, 3, 5, 8, 5, 7, 4, 5, 3, 2, 3, 1, 3), nrow = 2, byrow = TRUE)
cat(interpret(ratings_mle(counts, products = c("Ref", "Test"), delta = 0.5)), "\n")
cat(interpret(ratings_bayes(counts, products = c("Ref", "Test"), delta = 0.5)), "\n")
ratings_mle(c(10, 15, 20, 25, 18), scale_type = "jar", delta = 0.5)$ideal_proportions
```

### Compare rankings and sweep soft weights

Rows go from lowest to highest. Records with positive soft weight contribute the stated distribution over complete permutations. Compare the human-only Bayesian and MLE results first.

```python
from sensbayes import ranking_bayes, ranking_mle

rows = [("A", "B"), ("B", "A")]
counts = [12, 8]
print(ranking_bayes(rows, counts=counts).interpret())
print(ranking_mle(rows, counts=counts).interpret())

for weight in (0, 0.25, 1.0):
    soft = {"items": ("A", "B"), "probs": {("A", "B"): 0.8, ("B", "A"): 0.2},
            "weight": weight}
    fit = ranking_bayes(rows, counts=counts, soft_pmfs=[soft])
    print(weight, fit.product_summary[["product", "prob_best"]])
```

```r
library(sensBayes)

rows <- list(c("A", "B"), c("B", "A"))
counts <- c(12, 8)
cat(interpret(ranking_bayes(rows, counts = counts)), "\n")
cat(interpret(ranking_mle(rows, counts = counts)), "\n")
for (weight in c(0, .25, 1)) {
  soft <- list(items = c("A", "B"), permutations = rows,
               probs = c(.8, .2), weight = weight)
  fit <- ranking_bayes(rows, counts = counts, soft_pmfs = list(soft))
  print(list(weight = weight, chances = fit$product_summary[c("product", "prob_best")]))
}
```
