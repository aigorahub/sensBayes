# Protocols and psychometric surrogates

`sensBayes` supports **nine Thurstonian sensory discrimination protocols** across Python and R: six 1D forced-choice protocols parameterized by sensitivity $d' \ge 0$, and three 2D signal-detection protocols parameterized by sensitivity $d'$ and decision criterion $\tau$.

Protocol names are case- and punctuation-insensitive via `normalize_protocol()`, accepting both `sensR` camelCase names (`"twoAFC"`, `"threeAFC"`, `"AnotA"`, `"twoAC"`) and hyphenated or shorthand aliases (`"2-AFC"`, `"duo-trio"`, `"tri"`, `"A-not-A"`, `"same-different"`, `"2-AC"`).

## Six 1D forced-choice protocols

In 1D forced-choice protocols, $k$ correct responses out of $n$ independent trials follow:

$$k \mid d' \sim \text{Binomial}\bigl(n,\, \Psi(d')\bigr)$$

where $\Psi(d') \in [p_{\text{guess}}, 1]$ is the Thurstonian psychometric function mapping sensitivity $d' \ge 0$ to the probability of a correct response.

| Protocol | Canonical Key | Accepted Aliases | Guessing $p_g$ | Psychometric Evaluation | Max Abs. Error on $[0, 8]$ |
| --- | --- | --- | :---: | --- | :---: |
| **2-AFC** | `"twoafc"` | `"2-AFC"`, `"2afc"`, `"twoAFC"` | $1/2$ | Closed-form: $\Phi(d' / \sqrt{2})$ | Exact ($\sim 10^{-16}$) |
| **Duo-Trio** | `"duotrio"` | `"duo-trio"`, `"duo"` | $1/2$ | Closed-form: $1 - \Phi(d'/\sqrt{2}) - \Phi(d'/\sqrt{6}) + 2\,\Phi(d'/\sqrt{2})\Phi(d'/\sqrt{6})$ | Exact ($\sim 10^{-16}$) |
| **3-AFC** | `"threeafc"` | `"3-AFC"`, `"3afc"`, `"threeAFC"` | $1/3$ | Degree-32 Chebyshev + $C^1$ tail | $6.88 \times 10^{-15}$ |
| **Triangle** | `"triangle"` | `"tri"` | $1/3$ | Degree-32 Chebyshev + $C^1$ tail | $7.22 \times 10^{-15}$ |
| **Tetrad** | `"tetrad"` | `"tetrad"` | $1/3$ | Degree-32 Chebyshev + $C^1$ tail | $5.33 \times 10^{-15}$ |
| **Hexad** | `"hexad"` | `"hexad"` | $1/10$ | Degree-32 Chebyshev + $C^1$ tail | $2.93 \times 10^{-13}$ |

### Shared degree-32 Chebyshev surrogates

Protocols whose exact Thurstonian integrals lack elementary closed forms (`triangle`, `3-AFC`, `tetrad`, `hexad`) are evaluated from a **single shared coefficient file** (`shared/chebyshev_coeffs.json`) packaged identically in both Python and R:

- **Interior domain ($d' \in [0, 8]$):** Clenshaw evaluation of a degree-32 Chebyshev polynomial series

$$\Psi(d') = \sum_{k=0}^{32} c_k\, T_k(t), \qquad t = \frac{2 d' - 8}{8} \in [-1, 1]$$

- **$C^1$-smooth exponential tail ($d' > 8$):** Analytic log-complement extrapolation matched in value and first derivative at $d' = 8$:

$$\log\bigl(1 - \Psi(d')\bigr) = \log(1 - p_{\max}) - \lambda\,(d' - 8), \qquad \Psi(d') = 1 - (1 - p_{\max}) e^{-\lambda (d' - 8)}$$

Because the surrogate is pure arithmetic (no numerical inner quadrature inside the likelihood), it differentiates cleanly across **Numba**, **PyTensor / nutpie**, **JAX / NumPyro**, **Stan**, and **pure base R**, guaranteeing exact cross-language agreement while keeping `log(1 - Psi(d'))` finite even at extreme $d'$.

### Evaluating psychometric functions directly

=== "Python"

    ```python
    from sensbayes.surrogates import log1m_psi, normalize_protocol, p_guess, psi

    print(normalize_protocol("3-AFC"))       # "threeafc"
    print(p_guess("triangle"))               # 0.3333333333333333
    print(psi([0.0, 1.0, 2.0], "triangle"))  # array([0.3333..., 0.4180..., 0.6048...])
    print(log1m_psi(12.0, "tetrad"))         # finite analytic log-tail (never -inf)
    ```

=== "R"

    ```r
    library(sensBayes)

    normalize_protocol("3-AFC")              # "threeafc"
    p_guess("triangle")                      # 0.3333333
    psi(c(0, 1, 2), "triangle")              # c(0.3333..., 0.4180..., 0.6048...)
    log1m_psi(12, "tetrad")                  # finite analytic log-tail (never -Inf)
    ```

## Equal-covariance sensory dimensions

Choose `dim=2` or `dim=3` in Python and R to compare the same data under two or three sensory dimensions. The default `dim=1` uses the original links. The dimensions describe the latent sensory space. The same-different model still estimates two parameters, sensitivity and a decision threshold.

| Protocol | Decision rule with multiple dimensions |
| --- | --- |
| Tetrad (unspecified) | Choose the pairing with the smallest **sum of squared** distances between paired samples. Equivalently, maximize the squared separation of the two pair centroids. |
| Triangle | Select the closest pair and designate the remaining sample as the odd one. |
| Duo-Trio | Select the sample nearest the reference. |
| Same-Different | Respond “same” if the distance between the samples is below the threshold. |

Three Tetrad rules can choose different pairings in dimensions 2 and 3:

- **Summed squared distances** minimizes the total squared distance within the two pairs. This is the sensBayes rule and is equivalent to maximizing the separation between pair centroids.
- **Summed unsquared distances** minimizes the total Euclidean distance within the two pairs.
- **Closest-pair-first** takes the closest two samples as the first pair and puts the remaining samples together.

In one dimension the two summed-distance rules coincide. Ennis, Ennis, Yip, and O’Mahony (1998) is the univariate reference for unspecified Tetrad.

Distances use the common within-product covariance as the metric. In coordinates where that covariance is the identity, $d'$ is the length of the difference between the product means.

For Tetrad, $\Psi(d') = E[F_{\chi^2_m}(Q)^2]$ for $Q$ distributed as noncentral chi-square with $m$ degrees of freedom and noncentrality $(d')^2$. In dimension 2 this simplifies to $1-e^{-(d')^2/4}+e^{-(d')^2/3}/3$. For Duo-Trio, $\Psi(d')$ is the probability that one independent noncentral chi-square draw exceeds another, both with $m$ degrees of freedom and respective noncentralities $(d')^2(2+\sqrt{3})/6$ and $(d')^2(2-\sqrt{3})/6$. For Triangle, the reference integral conditions on the distance from the odd sample to the midpoint of the matching pair.

Python and R share degree-56 Chebyshev coefficients for the log failure probability in these three forced-choice protocols. Over $[0,8]$, the generation checks give absolute errors below $10^{-12}$ for both $\Psi$ and $\log(1-\Psi)$. The exponential continuation above 8 matches the value and slope at the boundary. Same-Different instead uses central and noncentral chi-square probabilities directly.

At a correct-response rate of 55% on Tetrad, the implied $d'$ rises from **1.195** to **1.359** and **1.475** as dimension increases from 1 to 3. A single pair's responses do not identify both the sensory dimension and sensitivity. Choose a dimension based on the design or external evidence, or report how the decision changes across plausible dimensions. Keep the dimension fixed across historical borrowing, conflict checks, and planning.

=== "Python"

    ```python
    from sensbayes import discrim_bayes, interpret

    for dim in (1, 2, 3):
        print(interpret(discrim_bayes(33, 60, method="tetrad", dim=dim)))
    ```

=== "R"

    ```r
    for (dim in 1:3) {
      cat(sensBayes::interpret(sensBayes::discrim_bayes(33, 60, method = "tetrad", dim = dim)), "\n")
    }
    ```

Use `dim` in `assurance()` (Python), historical borrowing, and `hierarchical_discrim()` for Tetrad, Triangle, and Duo-Trio. Same-Different uses its two response rows in Tier 1 `discrim_bayes()`. Directional 2-AFC, 3-AFC, A-not-A and 2-AC use `dim=1`. Hexad currently uses `dim=1`.

### Sources

The implementation was inspired by Greengard, Hong, Brainard, and Williams (2026), particularly their affine covariance-metric reduction, their equal-covariance Duo-Trio reduction to one scalar, and their suggestion to extend it to Tetrad. [Fast likelihood evaluation for multivariate sensory discrimination models](https://arxiv.org/abs/2611.28865v1)

- Ennis and Mullen (1985), *The effect of dimensionality on results from the triangular method*, and Ennis and Mullen (1986), *A multivariate model for discrimination methods*, Journal of Mathematical Psychology 30, 206–219. [1985 paper](https://doi.org/10.1093/chemse/10.4.605)
- Kapenga, Mullen, de Doncker, and Ennis (1987), *The integration of the multivariate normal density function for the triangular method*, Numerical Integration, pp. 321–328.
- Ennis and Johnson (1994), *A general model for preferential and triadic choice in terms of central F distribution functions*, Psychometrika 59(1), 91–96.
- Ennis, Ennis, Yip, and O’Mahony (1998), *Thurstonian models for variants of the method of tetrads*, the univariate reference for unspecified Tetrad. [1998 paper](https://doi.org/10.1111/j.2044-8317.1998.tb00677.x)

## Three 2D signal-detection protocols

The three 2D protocols jointly model sensory discriminability $d'$ and an assessor decision criterion / threshold $\tau$, and are supported in Tier 1 exact quadrature in both Python and R.

### A-not-A (`"anota"`, `"A-not-A"`, `"AnotA"`)

Assessors evaluate single samples as `"A"` or `"not-A"`. Given $n_A$ A-samples with $h$ hits (`"A"` responses) and $n_{\text{not-}A}$ Not-A samples with $f$ false alarms (`"A"` responses):

$$P(\text{"A"} \mid A) = \Phi(d' - \tau), \qquad P(\text{"A"} \mid \text{not-}A) = \Phi(-\tau)$$

- **Parameters:** $d'$ (default bounds $[0, 8]$ or $[-8, 8]$ for a signed prior, default prior $\text{HalfNormal}(1.5)$) and unconstrained criterion $\tau \in \mathbb{R}$ (default bounds $[-5, 5]$, default prior $\text{Normal}(0, 2)$).
- **Count arguments:** Follows `sensR::AnotA(x1, n1, x2, n2)` semantics (see [Modeling conventions](conventions.md#a-not-a-argument-semantics)).

### Same-Different (`"samediff"`, `"same-different"`)

Assessors evaluate pairs that are truly *same* or *different* and respond `"same"` or `"different"`. Counts are supplied as `(ss, ds, sd, dd)` = (same-answer on same-pair, different-answer on same-pair, same-answer on different-pair, different-answer on different-pair):

$$P(\text{"same"} \mid \text{same}) = 2\,\Phi(\tau / \sqrt{2}) - 1, \qquad P(\text{"same"} \mid \text{diff}) = \Phi\!\left(\frac{\tau - d'}{\sqrt{2}}\right) - \Phi\!\left(\frac{-\tau - d'}{\sqrt{2}}\right)$$

In $m$ sensory dimensions, the two “same” probabilities are $F_{\chi^2_m}(\tau^2/2)$ and $F_{\chi'^2_m((d')^2/2)}(\tau^2/2)$, respectively. The scalar normal formulas above are the $m=1$ case.

- **Parameters:** $d' \ge 0$ (default bounds $[0, 8]$, default prior $\text{HalfNormal}(1.5)$) and positive threshold $\tau > 0$ (default bounds $(10^{-6}, 5]$, default prior $\text{HalfNormal}(2.0)$).

### 2-AC (`"twoac"`, `"2-AC"`, `"twoAC"`)

Two-Alternative Forced Choice with a `"no preference"` / `"no difference"` option. Counts are supplied as `(n_a, n_no_pref, n_b)`:

$$P(\text{"A"}) = \Phi\!\left(\frac{-\tau - d'}{\sqrt{2}}\right), \qquad P(\text{"no pref"}) = \Phi\!\left(\frac{\tau - d'}{\sqrt{2}}\right) - \Phi\!\left(\frac{-\tau - d'}{\sqrt{2}}\right), \qquad P(\text{"B"}) = \Phi\!\left(\frac{d' - \tau}{\sqrt{2}}\right)$$

- **Parameters:** $d'$ (default bounds $[0, 8]$ for non-negative priors, or $[-8, 8]$ when an unconstrained prior such as `Normal(0, 1.5)` is supplied) and positive threshold $\tau > 0$ (default bounds $(10^{-6}, 5]$, default prior $\text{HalfNormal}(2.0)$).
- Positive $d'$ corresponds to preference/higher intensity for **B** over **A** (matching `sensR::twoAC`).
