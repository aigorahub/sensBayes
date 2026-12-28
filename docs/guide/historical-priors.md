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

Supply a common `method` when the input lacks a protocol column. With mixed histories, pass the new test's method explicitly when evaluating conflict. Counts must satisfy `0 <= correct <= total <= 2147483647` with positive totals. When fewer than three studies are available, the hyperprior has more influence on the heterogeneity estimate and the fit emits a warning. For equal-covariance multidimensional sensitivity (`dim = 2, 3`), restrict histories to `tetrad`, `triangle`, and `duotrio` and keep `dim` identical across `prior_from_history()`, `discrim_bayes()`, `assurance()`, `prior_ess()`, and conflict checks; mismatched historical prior dimensions are rejected automatically ([Equal-covariance sensory dimensions](protocols.md#equal-covariance-sensory-dimensions)).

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

The conflict check conditions each component on d′ in [0, 8]. `bf_conflict` is the conditional predictive likelihood of the new count under the safeguard divided by the likelihood under the historical prior. The inclusive predictive-tail probability is $\min(1, 2 \min(P[K \le k], P[K \ge k]))$. A tail below 0.05 or a Bayes factor of at least 3 is labeled strong conflict. The mild thresholds are 0.15 and 1.5. The posterior safeguard weight uses the raw bounded evidences with the original mixture weights, matching the corresponding component of the analysis fit. At zero initial safeguard weight, the conflict diagnostics still run. The posterior safeguard weight is zero, and the analysis fit has no fallback component.

`prior_ess()` is a pre-data estimate of how many trials under the selected protocol would supply comparable precision. It conditions both priors on [0, 8]. For each trial count $n$ it calculates the predictive average of the reference posterior variance,

$$
V_{\rm ref}(n) =
\sum_{k=0}^n P_{\rm prior}(K=k\mid n)
\operatorname{Var}_{\rm ref}(d'\mid K=k,n).
$$

The default reference is HalfNormal(1.5). If the analysis prior variance is at least the reference prior variance, the effective size is zero. Otherwise the search checks trial counts in order and interpolates the first time $V_{\rm ref}(n)$ reaches the analysis prior's variance. If no crossing occurs through `n_max`, Python sets `capped` when `return_details=True`, and R sets the `"capped"` attribute. The estimate depends on the protocol, prior, and reference.

The expected local information ratio proposed by [Neuenschwander et al. (2020)](https://doi.org/10.1111/biom.13252) divides prior information by Fisher information. That denominator approaches zero quadratically at chance for Triangle, Tetrad, Duo-trio, and Hexad. The expected ratio can diverge when the prior density and prior information are positive there. Variance matching gives a bounded-window comparison that can be used with those protocols.

## Plan with history

Open **Priors and protocols → Use past tests** in either dashboard. Try the synthetic *Consistent category* and *Prior conflict* examples, or paste your own [historical CSV](dashboards.md#use-past-tests). Start with the comparison against **No history**. Look at the resulting intervals, the weight on the historical prior, and the chance that a difference exceeds your threshold. When there is strong conflict, the app leaves the pre-data trial-equivalent figure out of its headline and flags the follow-up design implication in **Details**.

In **Sample size → Details**, a historical library can inform the distribution of plausible new-study differences. Select it as the design prior and keep the analysis prior at HalfNormal(1.5) to plan from past tests while analyzing the follow-up on its own. You can also use historical information for the analysis prior. In that case it includes the current safeguard.

For a difference or similarity objective, the Frequentist curve uses exact one-sided binomial power at the assumed d′, or at the design prior's mean conditional on [0, 8]. The Bayesian curve averages the probability of meeting the posterior decision criterion across the design prior. If the target is reached and held, the table reports the first sample size that holds it through the displayed maximum. It also reports the probability of a false confirmation when the true d′ equals the chosen limit. This boundary risk can differ across approaches and can rise when the analysis prior alone strongly favors the decision. Check it before choosing a consumer-relevant threshold and certainty level.

The sensory motivation for choosing a meaningful difference before testing is discussed by Ennis, J., Jenner, M., & Hodgson, G. (2020). “How to Conduct Business Relevant Difference Testing.” Poster P1, Sensometrics 2020 (October 6–9, 2020).
