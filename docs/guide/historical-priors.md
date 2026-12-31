# Historical priors for sensory discrimination

Past tests can help estimate a new product difference when the studies are comparable. A historical prior makes that borrowing explicit. Fit the prior from completed studies, then use it to analyze a new test or to express uncertainty when planning a follow-up.

## Fit a prior and analyze a new test

Use one row per completed study, with correct responses, total trials, and the protocol. The supported protocols are 2-AFC, 3-AFC, Duo-trio, Triangle, Tetrad, and Hexad. You can combine protocols because each study's probability of a correct response is mapped to the same Thurstonian d′ scale through its own psychometric function. Pool studies whose product differences, populations, and testing conditions are sufficiently comparable.

=== "Python"

    ```python
    from sensbayes import discrim_bayes, prior_ess, prior_from_history

    past = [
        (12, 30, "Triangle"), (11, 28, "Triangle"),
        (16, 31, "Tetrad"), (13, 29, "Tetrad"),
        (21, 30, "2-AFC"), (18, 28, "2-AFC"),
    ]
    history = prior_from_history(past, robust_weight=0.20, l1_tol=0.05)
    fit = discrim_bayes(16, 31, method="Tetrad", dprime_prior=history.prior)

    print(fit.hdi(0.95), fit.prob_different(1.5))
    print(history.evaluate_conflict(16, 31, method="Tetrad"))
    print(prior_ess(history.prior, "Tetrad", return_details=True))
    ```

=== "R"

    ```r
    library(sensBayes)

    past <- data.frame(
      correct = c(12, 11, 16, 13, 21, 18),
      total = c(30, 28, 31, 29, 30, 28),
      protocol = c("Triangle", "Triangle", "Tetrad", "Tetrad", "2-AFC", "2-AFC")
    )
    history <- prior_from_history(past, robust_weight = 0.20, l1_tol = 0.05)
    fit <- discrim_bayes(16, 31, method = "Tetrad", dprime_prior = history$prior)

    print(hdi(fit, prob = 0.95))
    print(prob_different(fit, 1.5))
    print(prior_conflict(history, 16, 31, method = "Tetrad"))
    print(prior_ess(history$prior, "Tetrad"))
    ```

Supply a common `method` when the input lacks a protocol column. For mixed histories without a target protocol, pass the new test's method when evaluating conflict. Counts must satisfy `0 <= correct <= total <= 2147483647` with positive totals. When fewer than three studies are available, the hyperprior has more influence on the heterogeneity estimate and the fit emits a warning. For equal-covariance multidimensional sensitivity (`dim = 2, 3`), restrict histories to `tetrad`, `triangle`, and `duotrio` and keep `dim` identical across `prior_from_history()`, `discrim_bayes()`, `assurance()`, `prior_ess()`, and conflict checks; mismatched historical prior dimensions are rejected automatically ([Equal-covariance sensory dimensions](protocols.md#equal-covariance-sensory-dimensions)).

## How the model pools studies

For study $j$, let $k_j$ be its correct count, $n_j$ its trial count, and $m_j$ its protocol. The model is

$$
k_j \mid d_j \sim \operatorname{Binomial}(n_j, \Psi_{m_j}(d_j)), \qquad
d_j \mid \mu, \sigma \sim \operatorname{Normal}(\mu, \sigma^2)\big|_{[0,8]}.
$$

The default hyperpriors are $\mu \sim \operatorname{Normal}(0,2^2)|_{[-4,8]}$ and $\sigma \sim \operatorname{Normal}(0,1^2)|_{[0.02,4]}$. The second parameter is written as a variance here. The package's prior constructors take a standard deviation.

The hyperposterior multiplies these priors by each study's binomial likelihood integrated over its bounded, analytically normalized truncated normal. Composite Gauss–Legendre quadrature evaluates the two hyperparameter dimensions and refines the d′ grid around concentrated study likelihoods. Integrating the bounded normal against the resulting hyperposterior gives the meta-analytic-predictive density for a new study. The fit reports its moments, median, and shortest contiguous 95% interval, along with the hyperparameter summaries.

`map_prior` approximates that predictive density with one to four nonnegative truncated normals fitted by constrained EM. The fit chooses the smallest component count that meets `l1_tol` on an independently refined grid. The error includes any fitted mass above 8. If no candidate meets the tolerance, the fit returns the closest candidate and reports `l1_error` in a warning.

## Mixtures and the safeguard

Construct your own mixture with `Prior.mixture(components, weights)` in Python or `prior_mixture(components, weights)` in R. Weights must be finite and positive. The constructors normalize the weights and flatten nested mixtures to at most 16 atomic components. Disconnected support is allowed. Mixtures work in Tier 1 analysis and assurance. Tier 2 priors are atomic.

The historical result retains `map_prior`, the vague `robust_component` (default HalfNormal(1.5)), and its initial `robust_weight`. Use `prior` for analysis. It combines the two priors when the safeguard has positive weight and equals `map_prior` at zero. New data can shift weight toward the vague component when the historical predictions are a poor fit. This is the robust MAP construction described by [Schmidli et al. (2014)](https://doi.org/10.1111/biom.12242).

Tier 1 fits report `log_marginal_likelihood` for the complete observed counts, including the binomial or multinomial coefficient. The mixture weights in a fit give the component probabilities after observing the data. With mixtures for both d′ and τ, the joint weights form a matrix of d′ components by τ components, and its row and column sums give the marginal component weights. A reported HDI is the shortest contiguous interval of the requested probability. It may span a gap in a multimodal posterior.

## Interpreting agreement and prior size

The conflict check conditions each component on d′ in [0, 8]. `bf_conflict` is the conditional predictive likelihood of the new count under the safeguard divided by the likelihood under the historical prior. The inclusive predictive-tail probability is $\min(1, 2 \min(P[K \le k], P[K \ge k]))$. A predictive tail below 0.01 or a Bayes factor of at least 10 gives strong conflict. If neither condition holds, a tail below 0.05 or a Bayes factor of at least 3 gives mild conflict. These cutoffs approximate the 3.2 and 10 boundaries on Jeffreys's scale, as tabulated by Kass and Raftery (1995). The posterior safeguard weight uses the raw bounded evidences with the original mixture weights, matching the corresponding component of the analysis fit. At zero initial safeguard weight, the conflict diagnostics still run. The posterior safeguard weight is zero, and the analysis fit has no fallback component.

`prior_ess()` is a pre-data estimate of how many trials under the selected protocol would supply comparable precision. It conditions both priors on [0, 8]. For each trial count $n$ it calculates the predictive average of the reference posterior variance,

$$
V_{\rm ref}(n) =
\sum_{k=0}^n P_{\rm prior}(K=k\mid n)
\operatorname{Var}_{\rm ref}(d'\mid K=k,n).
$$

The default reference is HalfNormal(1.5). If the analysis prior variance is at least the reference prior variance, the effective size is zero. Otherwise the search checks trial counts in order and interpolates the first time $V_{\rm ref}(n)$ reaches the analysis prior's variance. If no crossing occurs through `n_max`, Python sets `capped` when `return_details=True`, and R sets the `"capped"` attribute. If the expected reference variance rises during the scan, both packages warn and record `non_monotone`. The estimate depends on the protocol, prior, and reference.

The expected local information ratio proposed by [Neuenschwander et al. (2020)](https://doi.org/10.1111/biom.13252) divides prior information by Fisher information. That denominator approaches zero quadratically at chance for Triangle, Tetrad, Duo-trio, and Hexad. The expected ratio can diverge when the prior density and prior information are positive there. Variance matching gives a bounded-window comparison that can be used with those protocols.


## Transfer across protocols

An archive and a new test can measure the same product difference with
different perceptual noise. The d-prime in a protocol is the product signal
divided by the perceptual standard deviation for that protocol. If Tetrad
has 20% more noise than Triangle for a product, the same signal that
produces a Triangle d-prime of 1.20 produces a Tetrad d-prime of 1.00.
[Ennis (2012), Equation 8](https://doi.org/10.1111/j.1745-459X.2012.00386.x)

A historical prior records its source protocols. Transferring an
uncalibrated prior across protocols, or using a mixed archive, emits one
equal-noise warning per fit or planning call. Use `protocol_noise="equal"`
in Python or `protocol_noise = "equal"` in R when equal noise is a
deliberate assumption. For a fixed adjustment, give each protocol a
positive relative standard deviation and set `target_method`. The ratios
between those values determine the calibration. Pooling or transferring across unspecified and specified-direction protocols also warns because their decision rules and sensitivity near chance differ. A paired calibration contributes uncertainty only when the history is transferred across protocols.

```python
from sensbayes import discrim_bayes, prior_from_history

history = prior_from_history(
    [(17, 30), (19, 30), (18, 30)],
    "triangle",
    target_method="tetrad",
    protocol_noise={"triangle": 1.0, "tetrad": 1.2},
    l1_tol=0.1,
)
fit = discrim_bayes(18, 31, method="tetrad", dprime_prior=history.prior)
print(history.evaluate_conflict(18, 31))
```

```r
past <- data.frame(correct = c(17, 19, 18), total = 30)
history <- prior_from_history(
  past, method = "triangle", target_method = "tetrad",
  protocol_noise = c(triangle = 1.0, tetrad = 1.2), l1_tol = .1
)
fit <- discrim_bayes(18, 31, method = "tetrad", dprime_prior = history$prior)
prior_conflict(history, 18, 31)
```

An explicitly targeted prior can only be used with that protocol. The
conflict check inherits that target when you omit the method. Retarget by
fitting a new prior from the original archive.

### Estimate relative noise from paired trials

`compare_protocols()` takes reference correct and total counts and target
correct and total counts for each pair. The two tests within a pair should
measure the same product difference. Compare within unspecified protocols
(Duo-Trio, Triangle, Tetrad, Hexad) or within specified-direction AFC
protocols (2-AFC, 3-AFC); mixing unspecified and specified tests conflates
perceptual noise with task-structure differences and is not advised. The
model estimates one shared noise ratio across the pairs. Fit individual
pairs or groups of comparable products when noise plausibly varies between
products.

```python
from sensbayes import compare_protocols

# Ennis (2012), Table 2, Spicy salsa: Triangle then Tetrad.
calibration = compare_protocols([(62, 132, 59, 132)])
print(calibration.interpret())
history = prior_from_history(
    [(17, 30), (19, 30), (18, 30)], "triangle",
    protocol_noise=calibration, l1_tol=0.1,
)
```

```r
paired <- data.frame(ref_correct = 62, ref_total = 132,
                     target_correct = 59, target_total = 132)
calibration <- compare_protocols(paired)
interpret(calibration)
history <- prior_from_history(
  past, method = "triangle", protocol_noise = calibration, l1_tol = .1
)
```

A calibration fit passed to `prior_from_history()` propagates uncertainty
in the noise ratio. The paired trials determine the ratio posterior. The archive contributes to
the predicted d-prime. Both languages
use deterministic quadrature.

`isopower_threshold()` gives the noise ratio at which both protocols have
equal power at a specified reference d-prime, for the same trial count
and significance level. It requires the same guessing rate and a
nonempty one-sided rejection region. At a Triangle d-prime of 1, the
Triangle-to-Tetrad threshold is about 1.424. The spicy-salsa fit puts
about 52% probability below that threshold. `asymptotic_isopower_limit()`
compares the local Pitman efficacies as d-prime approaches zero, giving
about 1.414 for Triangle to Tetrad. The dashboard's **Compare protocols**
view compares test efficiency. It uses no paired calibration data.

## Plan with history

Open **Priors and protocols → Use past tests** in either dashboard. Try the synthetic *Consistent category* and *Prior conflict* examples, or paste your own [historical CSV](dashboards.md#use-past-tests). Start with the comparison against **No history**. Look at the resulting intervals, the weight on the historical prior, and the chance that a difference exceeds your threshold. When there is strong conflict, the app leaves the pre-data trial-equivalent figure out of its headline and flags the follow-up design implication in **Details**.

In **Sample size → Details**, a historical library can inform the distribution of plausible new-study differences. Select it as the design prior and keep the analysis prior at HalfNormal(1.5) to plan from past tests while analyzing the follow-up on its own. You can also use historical information for the analysis prior. In that case it includes the current safeguard.

For a difference or similarity objective, the Frequentist curve uses exact one-sided binomial power at the assumed d′, or at the design prior's mean conditional on [0, 8]. The Bayesian curve averages the probability of meeting the posterior decision criterion across the design prior. If the target is reached and held, the table reports the first sample size that holds it through the displayed maximum. It also reports the probability of a false confirmation when the true d′ equals the chosen limit. This boundary risk can differ across approaches and can rise when the analysis prior alone strongly favors the decision. Check it before choosing a consumer-relevant threshold and certainty level.

The sensory motivation for choosing a meaningful difference before testing is discussed by Ennis, J., Jenner, M., & Hodgson, G. (2020). “How to Conduct Business Relevant Difference Testing.” Poster P1, Sensometrics 2020 (October 6–9, 2020).
