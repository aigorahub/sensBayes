# Thurstonian ranking

Use `ranking_bayes()` to estimate product locations and their differences from complete rankings of the items each subject actually saw. The likelihood follows the rank-induced dependency model of Ennis and Ennis (2013). Their paper also studied recovery from incomplete ranking data. Bayesian estimation of Thurstonian ranking models predates this implementation, including the Gibbs sampling work of Yao and Böckenholt (1999). [Ennis and Ennis (2013)](https://doi.org/10.1007/s00357-013-9125-8), [Yao and Böckenholt (1999)](https://doi.org/10.1348/000711099158973)

For likelihood-based estimates and Wald confidence intervals from an aggregate
study, use [`ranking_mle()`](#frequentist-ranking-fit). Both fits use the same
rank-induced likelihood and accept the same hard rankings, counts, and soft
ranking records.

## Fit a ranking study

Each row lists products from lowest to highest by default. Use `order="high_to_low"` for rankings entered from highest to lowest. The model keeps dependency thresholds in lowest-to-highest order under either setting.

=== "Python"

    ```python
    from sensbayes import ranking_bayes

    fit = ranking_bayes(
        [("A", "B", "C"), ("A", "C", "B"), ("B", "A", "C")],
        counts=[16, 8, 4],
        products=["A", "B", "C"],
        reference="A",
        delta=0.5,
    )
    print(fit.summary())
    print(fit.pairwise_summary)
    fit.plot()
    ```

=== "R"

    ```r
    library(sensBayes)

    fit <- ranking_bayes(
      list(c("A", "B", "C"), c("A", "C", "B"), c("B", "A", "C")),
      counts = c(16, 8, 4),
      products = c("A", "B", "C"),
      reference = "A",
      delta = 0.5
    )
    summary(fit)
    fit$pairwise_summary
    plot(fit)
    ```

`product_summary` reports posterior locations, shortest credible intervals, and the probability that each product has the highest latent location. In `rank_probabilities`, rank 1 is the highest latent location. `pairwise_summary` reports directed contrasts, including $P(\mu_a > \mu_b)$. With a threshold `delta`, it also reports $P(|\mu_a-\mu_b|\leq\delta)$ and $P(|\mu_a-\mu_b|>\delta)$. `predicted_probs` gives probabilities of future observed permutations in each active block of up to eight items.

## Analyze rankings in a local dashboard

Open **Ranking** in Streamlit or Shiny to try five presets or paste or
upload a `ranking,count[,weight,subject_id]` CSV. The app fits two- and
three-product equal-dependency aggregate studies automatically using
Tier 1 quadrature. For Tier 2, it checks for a sampler when needed and
waits for **Run ranking model**. Open **Details** to export product and
pairwise summaries as CSV and copy the code for the completed fit. The
[dashboard guide](dashboards.md#analyze-a-ranking-study) lists the presets
and upload limits.

## Combine blocks and weighted rankings

An incomplete-block study can present different subsets to different subjects. For hard rankings, check that every row lists exactly the items the subject saw. The model uses the items listed in that row as its block. For soft PMFs, it checks each permutation against the record’s explicit item list. The default `dependency="equal"` supports a mixture of block sizes. `dependency="free"` learns shared rank thresholds and requires a common active block size of at least three. Ties raise validation errors. Keep top-k results out of incomplete-block analyses. Data in separate comparison components cannot identify their relative offsets.
`ranking_bayes()` warns when the comparison graph is disconnected.
`ranking_mle()` returns `status="disconnected"` without emitting that warning.

A soft record contributes its expected log probability under a specified distribution of permutations. The example assigns a total weight of 0.25 to one decision model's forecast.

=== "Python"

    ```python
    soft = [{
        "items": ("A", "B", "C"),
        "probs": {("A", "B", "C"): 0.7, ("A", "C", "B"): 0.3},
        "weight": 0.25,
    }]
    fit = ranking_bayes([("A", "B", "C")], counts=[12], soft_pmfs=soft)
    ```

=== "R"

    ```r
    soft <- list(list(
      items = c("A", "B", "C"),
      permutations = list(c("A", "B", "C"), c("A", "C", "B")),
      probs = c(0.7, 0.3),
      weight = 0.25
    ))
    fit <- ranking_bayes(list(c("A", "B", "C")), counts = 12, soft_pmfs = soft)
    ```

Each soft PMF sums to one. An omitted permutation has zero mass. Hard counts multiply the corresponding row weight. Zero-mass rows are dropped after validation, and omitted products are inferred from the active rows. Increasing an active soft weight increases that record's influence. Choose weights that reflect the evidence you want to give each source, especially when a forecast was trained on the human observations in the fit. When `is_weighted_likelihood` is true, a reported log marginal likelihood is weighted cross-entropy pseudo-evidence. Weighted pseudo-evidence cannot serve as ordinary model evidence across weighting schemes. Unweighted hard-data evidence uses the ordered-sequence likelihood, including when observations are supplied as counts.

## Fit subject variation

Use `hierarchical_ranking_bayes()` with `subject_id` alongside hard rankings. Each soft record has its own `subject_id`. The same subject can contribute multiple blocks, and the fit requires at least two active subjects. It estimates population locations, subject-specific deviations, and `tau_mu`, the between-subject SD of any pairwise contrast on the d′ scale. The hierarchy's `predicted_probs` evaluates the permutation model at the posterior population locations. Use `subject_summary` for estimates of fitted subjects.

Two products and three products with equal dependency use deterministic quadrature by default in aggregate fits. Larger or free-dependency aggregate fits, and every hierarchical fit, use NUTS. Python supports PyMC with nutpie and native NumPyro. R uses CmdStan through `cmdstanr`. The optional backends load when used. See the [installation guide](../getting-started/installation.md) for dependencies.

## Scale and likelihood

An orthonormal Helmert basis $Q$ parameterizes the zero-sum location vector $\mu=Qz$. The default prior $z\sim\mathcal N(0,\sigma_d^2 I/2)$ with $\sigma_d=2.5$ gives every pairwise contrast SD $\sigma_d$, regardless of the number of products. A reference product only changes the locations shown in the output. `reference="mean"` reports centered locations, and the default sets the first product to zero.

For rank thresholds $0=r_1<\cdots<r_t=1$, the increments $\Delta_i=r_{i+1}-r_i$ set the adjacent differences' variances. In the rank-induced correlation matrix, entry $(i,j)$ is $1-|r_i-r_j|$. A permutation's unnormalized mass is the product of its adjacent Gaussian comparison probabilities, with arguments $(\mu_{\pi_{i+1}}-\mu_{\pi_i})/\sqrt{2\Delta_i+10^{-30}}$. Equal dependency fixes every increment at $1/(t-1)$. Free dependency uses a symmetric Dirichlet prior with default concentration 2 per increment.

The exact normalizer sums these masses over all permutations. A log-space Held–Karp dynamic program reduces the work from $O(t!\,t)$ for enumeration to $O(t^2 2^t)$. Running time still grows exponentially with block size. Numerical normalization and single-permutation evaluation support up to 12 items per block, and full posterior sampling was benchmarked through eight. `ranking_probs()` enumerates every permutation through eight items. Pass `permutation=` to evaluate a single path through size 12. Use its `log_probs` field to distinguish extremely small masses that round to zero when exponentiated.

For two products the signed likelihood reduces to the 2-AFC probability $\Phi(d'/\sqrt{2})$. The comparison to the package's nonnegative 2-AFC fit conditions the signed posterior on the same $[0,8]$ integration interval. Three-product aggregate fits integrate separate latent ordering regions to compute rank probabilities. One-dimensional marginal integration handles medians, intervals, and pairwise probability thresholds.

### Tier 1 quadrature with wide priors and large counts

The wide-prior quadrature refinements
resolve narrow likelihood transitions even when the prior is wide.
For two products, each direction gets its own count-dependent
integration breakpoints. For three products, the outer integration
compares changes on the scale of the posterior SD. With extreme counts,
the mode search uses a centered log likelihood to retain precision.
The tests compare the one-sided contrast intervals with refined
integration and an independent two-product CDF oracle. They also
check fixtures near the 32-bit count limit and up to a prior SD of
10⁸. Ordinary fits with the default prior avoid the extra transition
cuts and refinement where the base grid already agrees.

## Reproduce the published examples

`ennis2013_table3()` returns 24 permutation rows with counts totaling 1,000 outcomes from Table 3. The Fig. 2 benchmark independently retains each of the 1,000 individual outcomes with probability 0.5. It fits the 512 kept outcomes in the fixed fixture, then compares predicted counts against the full table. `mckeon_gifts()` returns 24 permutation rows with counts totaling 178 single-gift rankings from Table 4c.

The McKeon numerical MLE agrees with the published Table 4a estimates. At this sample size the default Dirichlet prior pulls the rank thresholds toward equal increments. The Bayesian fit still gives about 0.87 posterior probability that the first two ranks are more correlated than the last two. See [ranking benchmarks](benchmarks.md#ranking-benchmarks) for the measured normalization times and cross-engine checks.


## Frequentist ranking fit

`ranking_mle()` fits product locations by maximum likelihood. It uses the
same ranking order, product reference, and **Equal** or **Free** dependency
as the aggregate Bayesian fit. It runs without a sampler.

=== "Python"

    ```python
    from sensbayes import ranking_mle

    fit = ranking_mle([("A", "B"), ("B", "A")], counts=[12, 8],
                      delta=0.5, conf_level=0.90)
    print(fit.summary())
    print(fit.pairwise_summary)
    ```

=== "R"

    ```r
    fit <- sensBayes::ranking_mle(list(c("A", "B"), c("B", "A")),
                                counts = c(12, 8), delta = 0.5,
                                conf_level = 0.90)
    summary(fit)
    fit$pairwise_summary
    ```

The fit reports product locations on the chosen reference scale, pairwise
contrasts, and plug-in prediction probabilities for blocks of up to eight
items. With one block size it also reports rank thresholds and their
correlation matrix. Set `conf_level` to choose the coverage of the Wald
intervals. Supply `delta` to request the pairwise similarity p-value.

Check `converged` and `status_message` before using an estimate. The fit
distinguishes a disconnected comparison graph, separation, a free threshold
increment approaching zero, unidentified thresholds at coincident locations,
singular or ill-conditioned information, and numerical nonconvergence.
Wald standard errors and intervals require a certified fit.

With unweighted data and **Equal** dependency, the omnibus likelihood ratio
and Wald tests assess whether all product locations coincide. With **Free**
dependency, the rank thresholds are unidentified under that null (Davies
nonregularity). The fit omits both omnibus tests. It reports the equal
versus free threshold likelihood ratio test only when the restricted fit
is regular in the full model and product locations differ. Weighted or
soft observations use a pseudo-likelihood. Their standard errors and
intervals are model-based, and the fit omits p-values and information criteria.

In the dashboards, aggregate studies show the MLE alongside a Bayesian fit
when comparison is enabled. For tiers requiring a sampler, the MLE can
appear before you run the Bayesian model. See the [dashboard workflow](dashboards.md#analyze-a-ranking-study)
and [measured fit times](benchmarks.md#ranking-mle-checks).
