# Ordered-category ratings

Use `ratings_mle()`, `ratings_bayes()`, and `hierarchical_ratings_bayes()` to place products evaluated on ordered rating scales (such as 5- or 9-point hedonic acceptance, intensity, Just-About-Right (JAR), and Relative-to-Reference scales) onto the shared Thurstonian $d'$ scale (Thurstone 1927; Torgerson 1958; Christensen, Lee & Brockhoff 2011, 2012; Ennis, Rousseau & Ennis 2014).

This connects discrimination, ratings, and ranking on one perceptual metric and accepts both hard observations and weighted probabilistic rating distributions (`soft_pmfs`, such as semantic similarity rating distributions).

## Choose a scale type

Ratings come in two statistical forms. Absolute scales (hedonic liking, acceptance, and attribute intensity) use `scale_type="standard"`. Relative scales, where the middle category means "just about right" or "same as the reference", use `scale_type="jar"` or `"relative"`. Hedonic and intensity studies share one model: both place each product on a latent continuum with unit variance and free category boundaries. Only the reading of the latent scale changes, from more liked to more intense.

| Study | `scale_type` | Anchor at d′ = 0 | `prob_best` means |
| --- | --- | --- | --- |
| Hedonic or acceptance (9-point liking) | `"standard"` | Reference product (or zero-sum mean) | Chance the product is liked most |
| Attribute intensity (sweetness, bitterness) | `"standard"` | Reference product (or zero-sum mean) | Chance the product is most intense |
| Just-About-Right | `"jar"` | Middle category (ideal) | Chance the product is closest to ideal |
| Relative to a reference | `"relative"` | Middle category (same as reference) | Chance the product rates highest |

The dashboards label the standard scale **Hedonic or intensity** and include presets for each row: hedonic (7- and 9-point), sweetness intensity, JAR sweetness, saltiness relative to a reference, and panelist scale usage.

=== "Python"

    ```python
    from sensbayes import ratings_mle

    sweetness = [
        [6, 10, 9, 7, 4, 2, 1, 1, 0],
        [1, 2, 5, 8, 10, 7, 4, 2, 1],
        [0, 0, 1, 2, 4, 8, 11, 9, 5],
    ]
    fit = ratings_mle(sweetness, products=["2% sucrose", "5% sucrose", "8% sucrose"])
    print(fit.product_summary)
    ```

=== "R"

    ```r
    library(sensBayes)

    sweetness <- matrix(
      c(6, 10, 9, 7, 4, 2, 1, 1, 0,
        1, 2, 5, 8, 10, 7, 4, 2, 1,
        0, 0, 1, 2, 4, 8, 11, 9, 5),
      nrow = 3, byrow = TRUE
    )
    fit <- ratings_mle(sweetness, products = c("2% sucrose", "5% sucrose", "8% sucrose"))
    fit$product_summary
    ```

## Standard ordered-category scales (`scale_type="standard"`)

For products $i = 1, \dots, P$ ($P \ge 2$) rated across ordered categories $c = 1, \dots, K$ ($K \ge 2$), each evaluation is modeled as a latent draw $X_i \sim \mathcal{N}(\delta_i, 1)$ partitioned by strictly ordered boundaries $-\infty = \tau_0 < \tau_1 < \dots < \tau_{K-1} < \tau_K = +\infty$:

$$P(Y_i = c \mid \delta_i, \tau) = \Phi(\tau_c - \delta_i) - \Phi(\tau_{c-1} - \delta_i)$$

- **Identifiability**: By default the first product is anchored at $\delta_{\text{ref}} = 0$ (pass `reference="<product>"` to anchor another product, or `reference="mean"` for zero-sum reporting $\sum_i \delta_i = 0$). All pairwise contrasts, predicted probabilities, and omnibus test statistics are invariant to the choice of `reference`.
- **Exact connection to A-not-A**: When $P = 2$ and $K = 2$, the model reduces identically to the signal-detection A-not-A likelihood ($P(Y_1 = 2) = \Phi(-\tau_1)$ and $P(Y_2 = 2) = \Phi(d' - \tau_1)$).

=== "Python"

    ```python
    from sensbayes import interpret, ratings_bayes, ratings_mle

    counts = [
        [2, 4, 3, 5, 8, 5, 7],
        [4, 5, 3, 2, 3, 1, 3],
    ]
    mle = ratings_mle(counts, products=["Ref", "Test"], delta=0.5)
    print(mle.summary())
    print(mle.boundary_summary)
    print(interpret(mle))

    bayes = ratings_bayes(counts, products=["Ref", "Test"], delta=0.5)
    print(bayes.summary())
    print(bayes.pairwise_summary)
    bayes.plot()
    ```

=== "R"

    ```r
    library(sensBayes)

    counts <- matrix(
      c(2, 4, 3, 5, 8, 5, 7,
        4, 5, 3, 2, 3, 1, 3),
      nrow = 2, byrow = TRUE
    )
    mle <- ratings_mle(counts, products = c("Ref", "Test"), delta = 0.5)
    summary(mle)
    mle$boundary_summary
    cat(interpret(mle), "\n")

    bayes <- ratings_bayes(counts, products = c("Ref", "Test"), delta = 0.5)
    summary(bayes)
    bayes$pairwise_summary
    plot(bayes)
    ```

## Just-About-Right (JAR) and relative scales (`scale_type="jar"` / `"relative"`)

On an odd-category JAR or Relative-to-Reference scale with $K = 2m + 1$ ($K \ge 3$) ordered categories centered at the middle category ("Just About Right" / "Same as Reference"), each evaluation compares the perceived product $X_i \sim \mathcal{N}(\delta_i, 1)$ against the panelist's internal ideal or reference $X_0 \sim \mathcal{N}(0, 1)$. The perceived difference $D_i = X_i - X_0 \sim \mathcal{N}(\delta_i, 2)$ has variance $2$ (standard deviation $\sqrt{2}$), partitioned by $2m$ symmetric boundaries around zero:

$$-\infty = b_0 < -\tau_m < \dots < -\tau_1 < +\tau_1 < \dots < +\tau_m < b_K = +\infty$$

with $0 < \tau_1 < \dots < \tau_m$, giving category probabilities:

$$P(Y_i = c \mid \delta_i, \tau) = \Phi\!\left(\frac{b_c - \delta_i}{\sqrt{2}}\right) - \Phi\!\left(\frac{b_{c-1} - \delta_i}{\sqrt{2}}\right)$$

- **Anchoring**: The middle category anchors ideal/reference at $\delta = 0$, so even a single product ($P = 1$) is fully identified. Leave `reference` unset (`None` / `NULL`).
- **Ideal proportions**: `ideal_proportions` reports the predicted category probabilities at $\delta = 0$, $p_{\text{ideal}, c} = \Phi(b_c/\sqrt{2}) - \Phi(b_{c-1}/\sqrt{2})$ in aggregate models (or population-marginal $\Phi(b_c/\sqrt{2 + \tau_{\text{subject}}^2}) - \Phi(b_{c-1}/\sqrt{2 + \tau_{\text{subject}}^2})$ per draw in hierarchical models), which are symmetric around the middle category.
- **Exact connection to 2-AC**: When $P = 1$ and $K = 3$, the likelihood and default prior families ($\delta_1 \sim \mathcal{N}(0, \sigma_d^2)$, $\tau_1 \sim \text{HalfNormal}(\sigma_\tau)$) match `discrim_bayes(..., method="twoac")` with a signed Normal $d'$ prior (noting that `discrim_bayes` integrates over its default finite grid bounds `[-8, 8]` and `(1e-6, 5]` while `ratings_bayes` samples the unbounded priors directly).
- **Preserved scale structure**: Empty categories are never dropped on JAR/relative scales so odd category symmetry is preserved. In `ratings_bayes(..., scale_type="jar")`, `prob_best` reports the posterior probability that each product is **closest to ideal** ($|\delta_i| = \min_j |\delta_j|$).

=== "Python"

    ```python
    from sensbayes import ratings_bayes, ratings_mle

    jar_counts = [10, 15, 20, 25, 18]
    mle = ratings_mle(jar_counts, scale_type="jar", delta=0.5)
    print(mle.product_summary)
    print(mle.ideal_proportions)

    bayes = ratings_bayes(jar_counts, scale_type="jar", delta=0.5)
    print(bayes.ideal_proportions)
    ```

=== "R"

    ```r
    library(sensBayes)

    jar_counts <- c(10, 15, 20, 25, 18)
    mle <- ratings_mle(jar_counts, scale_type = "jar", delta = 0.5)
    mle$product_summary
    mle$ideal_proportions

    bayes <- ratings_bayes(jar_counts, scale_type = "jar", delta = 0.5)
    bayes$ideal_proportions
    ```

## Input formats and weighted `soft_pmfs`

Both `ratings_mle()` and `ratings_bayes()` accept:

1. **Count tables (`counts`)**: A $P \times K$ count matrix or data frame (or a length-$K$ vector for a single-product JAR/relative study).
2. **Individual-level data (`data` or `product` + `rating`)**: A long table with `product` and `rating` columns (plus optional `weight`, `count`, and `subject_id`). For `scale_type="jar"` or `"relative"`, always pass `n_categories` or `categories` so the middle (ideal/reference) category is fixed unambiguously; for `scale_type="standard"`, pass `n_categories` or `categories` when extreme scale categories were unobserved.
3. **Probabilistic rating distributions (`soft_pmfs`)**: Combined with hard ratings or supplied alone. Each record specifies `product`, a length-$K$ probability vector `probs` summing to 1, and an optional nonnegative `weight` (default `1.0`), contributing weighted cross-entropy mass $w_r \sum_c q_{r,c} \log p_{i,c}(\delta_i, \tau)$.

=== "Python"

    ```python
    soft = [
        {"product": "Ref", "probs": [0.10, 0.25, 0.40, 0.20, 0.05], "weight": 0.5},
        {"product": "Test", "probs": [0.02, 0.08, 0.25, 0.40, 0.25], "weight": 0.5},
    ]
    fit = ratings_bayes(
        [[12, 18, 15, 8, 2], [4, 10, 16, 18, 7]],
        products=["Ref", "Test"],
        soft_pmfs=soft,
        delta=0.5,
    )
    ```

=== "R"

    ```r
    soft <- list(
      list(product = "Ref", probs = c(0.10, 0.25, 0.40, 0.20, 0.05), weight = 0.5),
      list(product = "Test", probs = c(0.02, 0.08, 0.25, 0.40, 0.25), weight = 0.5)
    )
    fit <- ratings_bayes(
      matrix(c(12, 18, 15, 8, 2, 4, 10, 16, 18, 7), nrow = 2, byrow = TRUE),
      products = c("Ref", "Test"),
      soft_pmfs = soft,
      delta = 0.5
    )
    ```

Whenever active `soft_pmfs` or non-unit `weights` are present, `is_weighted_likelihood` is `True` (`TRUE`). Always compare weighted fits against human-only data (`weight = 0`) as a sensitivity check. In `ratings_mle()`, weighted fits emit a note and omit frequentist p-values, AIC, BIC, and omnibus tests. The Bayesian ratings functions warn that their credible intervals depend on the selected weights.

## Frequentist diagnostics and Bayesian regularization

`ratings_mle()` uses exact analytical gradients, exact observed Fisher information Hessians, and convex recession-cone checks to diagnose non-regular datasets before reporting Wald intervals:

- **Empty categories**: On standard scales, completely unobserved categories are dropped with a warning while raw `rating_mean` stays on the original $1 \dots K$ scale. On JAR/relative scales, an empty middle category or empty symmetric pair returns `status = "boundary"`.
- **Complete or quasi-complete separation**: Products concentrated at extreme categories or disjoint category intervals return `status = "separated"` with `converged = False` (`FALSE`).
- **Zero-variance interior products**: A product rated entirely in a single interior category (when another product spans both sides of that category) has a unique finite interior MLE and converges cleanly.
- **Bayesian inference**: `ratings_bayes()` puts permutation-invariant Helmert priors $z \sim \mathcal{N}(0, \sigma_d^2 / 2 \, I_{P-1})$ (default $\sigma_d = 2.5$, giving every pairwise contrast SD $2.5$) on standard locations, $\delta_i \sim \mathcal{N}(0, \sigma_d^2)$ on JAR/relative locations, ordered $\mathcal{N}(0, 2)$ priors on standard boundaries, and positive-ordered $\text{HalfNormal}(2)$ priors on JAR/relative half-boundaries. Separated, zero-variance, and empty-category tables yield finite credible intervals (always inspect `diagnostics` and increase `target_accept` / `adapt_delta` if extreme separation causes any divergent transitions).

## Hierarchical panelist scale usage (`hierarchical_ratings_bayes()`)

Individual panelists often differ systematically in how high or low they use a rating scale. `hierarchical_ratings_bayes()` models subject-level random intercepts (scale-usage shifts) via a non-centered parameterization:

$$X_{s,i} \sim \mathcal{N}(\delta_i + u_s, \; \sigma^2), \qquad u_s = \tau_{\text{subject}} z_{\text{subject}, s}, \qquad \tau_{\text{subject}} \sim \text{HalfNormal}(\sigma_{\text{subject}}), \quad z_{\text{subject}, s} \sim \mathcal{N}(0, 1)$$

Passing individual-level ratings with `subject_id` (requiring at least two active subjects) returns population `product_summary`, `boundary_summary`, `pairwise_summary`, population-marginal `predicted_probs` and (for JAR/relative scales) population-marginal `ideal_proportions` (integrating over a random panelist's scale-usage shift via $\sqrt{\sigma^2 + \tau_{\text{subject}}^2}$ per draw so predictions compare directly to pooled observations), `tau_subject_summary`, `subject_summary`, and full convergence diagnostics across PyMC (`nutpie`), native NumPyro, and CmdStan (`cmdstanr`).

=== "Python"

    ```python
    import pandas as pd
    from sensbayes import hierarchical_ratings_bayes

    df = pd.DataFrame({
        "subject_id": ["S1", "S1", "S2", "S2", "S3", "S3", "S4", "S4"],
        "product": ["A", "B", "A", "B", "A", "B", "A", "B"],
        "rating": [2, 4, 3, 5, 1, 3, 2, 4],
    })
    hfit = hierarchical_ratings_bayes(data=df, n_categories=5, delta=0.5)
    print(hfit.summary())
    print(hfit.tau_subject_summary)
    ```

=== "R"

    ```r
    library(sensBayes)

    df <- data.frame(
      subject_id = c("S1", "S1", "S2", "S2", "S3", "S3", "S4", "S4"),
      product = c("A", "B", "A", "B", "A", "B", "A", "B"),
      rating = c(2, 4, 3, 5, 1, 3, 2, 4)
    )
    hfit <- hierarchical_ratings_bayes(data = df, n_categories = 5L, delta = 0.5)
    summary(hfit)
    hfit$tau_subject_summary
    ```

## References

- Thurstone, L. L. (1927). A law of comparative judgment. *Psychological Review*, 34(4), 273–286.
- Torgerson, W. S. (1958). *Theory and Methods of Scaling*. Wiley.
- Christensen, R. H. B., Lee, H.-S., & Brockhoff, P. B. (2011). Statistical and Thurstonian models for the A-not A protocol with and without sureness. *Food Quality and Preference*, 22(6), 542–549.
- Christensen, R. H. B., Lee, H.-S., & Brockhoff, P. B. (2012). Estimation of the Thurstonian model for the 2-AC protocol. *Food Quality and Preference*, 24(1), 119–128.
- Ennis, J. M., Rousseau, B., & Ennis, D. M. (2014). Sensory difference tests as measurement instruments: A review of recent advances. *Journal of Sensory Studies*, 29(2), 89–102.
