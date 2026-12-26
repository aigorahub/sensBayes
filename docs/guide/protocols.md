# Protocols & Psychometric Surrogates

`sensBayes` supports **nine Thurstonian sensory discrimination protocols** across Python and R: six 1D forced-choice protocols parameterized by sensitivity $d' \ge 0$, and three 2D signal-detection protocols parameterized by sensitivity $d'$ and decision criterion $\tau$.

Protocol names are case- and punctuation-insensitive via `normalize_protocol()`, accepting both `sensR` camelCase names (`"twoAFC"`, `"threeAFC"`, `"AnotA"`, `"twoAC"`) and hyphenated or shorthand aliases (`"2-AFC"`, `"duo-trio"`, `"tri"`, `"A-not-A"`, `"same-different"`, `"2-AC"`).

## Six 1D Forced-Choice Protocols

In 1D forced-choice protocols, $k$ correct responses out of $n$ independent trials follow:

$$k \mid d' \sim \text{Binomial}\bigl(n,\, \Psi(d')\bigr)$$

where $\Psi(d') \in [p_{\text{guess}}, 1]$ is the Thurstonian psychometric function mapping sensitivity $d' \ge 0$ to the probability of a correct response.

| Protocol | Canonical Key | Accepted Aliases | Guessing $p_g$ | Psychometric Evaluation | Max Abs. Error on $[0, 8]$ |
| --- | --- | --- | :---: | --- | :---: |
| **2-AFC** | `"twoafc"` | `"2-AFC"`, `"2afc"`, `"twoAFC"` | $1/2$ | Closed-form: $\Phi(d' / \sqrt{2})$ | Exact ($\sim 10^{-16}$) |
| **Duo-Trio** | `"duotrio"` | `"duo-trio"`, `"duo"` | $1/2$ | Closed-form: $1 - \Phi(d'/\sqrt{2}) - \Phi(d'/\sqrt{6}) + 2\,\Phi(d'/\sqrt{2})\Phi(d'/\sqrt{6})$ | Exact ($\sim 10^{-16}$) |
| **3-AFC** | `"threeafc"` | `"3-AFC"`, `"3afc"`, `"threeAFC"` | $1/3$ | Degree-32 Chebyshev + $C^1$ tail | $6.66 \times 10^{-15}$ |
| **Triangle** | `"triangle"` | `"tri"` | $1/3$ | Degree-32 Chebyshev + $C^1$ tail | $6.88 \times 10^{-15}$ |
| **Tetrad** | `"tetrad"` | `"tetrad"` | $1/3$ | Degree-32 Chebyshev + $C^1$ tail | $5.66 \times 10^{-15}$ |
| **Hexad** | `"hexad"` | `"hexad"` | $1/10$ | Degree-32 Chebyshev + $C^1$ tail | $2.93 \times 10^{-13}$ |

### Shared Degree-32 Chebyshev Surrogates

Protocols whose exact Thurstonian integrals lack elementary closed forms (`triangle`, `3-AFC`, `tetrad`, `hexad`) are evaluated from a **single shared coefficient file** (`shared/chebyshev_coeffs.json`) packaged identically in both Python and R:

- **Interior domain ($d' \in [0, 8]$):** Clenshaw evaluation of a degree-32 Chebyshev polynomial series

$$\Psi(d') = \sum_{k=0}^{32} c_k\, T_k(t), \qquad t = \frac{2 d' - 8}{8} \in [-1, 1]$$

- **$C^1$-smooth exponential tail ($d' > 8$):** Analytic log-complement extrapolation matched in value and first derivative at $d' = 8$:

$$\log\bigl(1 - \Psi(d')\bigr) = \log(1 - p_{\max}) - \lambda\,(d' - 8), \qquad \Psi(d') = 1 - (1 - p_{\max}) e^{-\lambda (d' - 8)}$$

Because the surrogate is pure arithmetic (no numerical inner quadrature inside the likelihood), it differentiates cleanly across **Numba**, **PyTensor / nutpie**, **JAX / NumPyro**, **Stan**, and **pure base R**, guaranteeing exact cross-language agreement while keeping `log(1 - Psi(d'))` finite even at extreme $d'$.

### Evaluating Psychometric Functions Directly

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

## Three 2D Signal-Detection Protocols

The three 2D protocols jointly model sensory discriminability $d'$ and an assessor decision criterion / threshold $\tau$, and are supported in Tier 1 exact quadrature in both Python and R.

### A-not-A (`"anota"`, `"A-not-A"`, `"AnotA"`)

Assessors evaluate single samples as `"A"` or `"not-A"`. Given $n_A$ A-samples with $h$ hits (`"A"` responses) and $n_{\text{not-}A}$ Not-A samples with $f$ false alarms (`"A"` responses):

$$P(\text{"A"} \mid A) = \Phi(d' - \tau), \qquad P(\text{"A"} \mid \text{not-}A) = \Phi(-\tau)$$

- **Parameters:** $d'$ (default bounds $[0, 8]$ or $[-8, 8]$ for a signed prior, default prior $\text{HalfNormal}(1.5)$) and unconstrained criterion $\tau \in \mathbb{R}$ (default bounds $[-5, 5]$, default prior $\text{Normal}(0, 2)$).
- **Count arguments:** Follows `sensR::AnotA(x1, n1, x2, n2)` semantics — see [Modeling Conventions](conventions.md#a-not-a-argument-semantics).

### Same-Different (`"samediff"`, `"same-different"`)

Assessors evaluate pairs that are truly *same* or *different* and respond `"same"` or `"different"`. Counts are supplied as `(ss, ds, sd, dd)` = (same-answer on same-pair, different-answer on same-pair, same-answer on different-pair, different-answer on different-pair):

$$P(\text{"same"} \mid \text{same}) = 2\,\Phi(\tau / \sqrt{2}) - 1, \qquad P(\text{"same"} \mid \text{diff}) = \Phi\!\left(\frac{\tau - d'}{\sqrt{2}}\right) - \Phi\!\left(\frac{-\tau - d'}{\sqrt{2}}\right)$$

- **Parameters:** $d' \ge 0$ (default bounds $[0, 8]$, default prior $\text{HalfNormal}(1.5)$) and positive threshold $\tau > 0$ (default bounds $(10^{-6}, 5]$, default prior $\text{HalfNormal}(2.0)$).

### 2-AC (`"twoac"`, `"2-AC"`, `"twoAC"`)

Two-Alternative Forced Choice with a `"no preference"` / `"no difference"` option. Counts are supplied as `(n_a, n_no_pref, n_b)`:

$$P(\text{"A"}) = \Phi\!\left(\frac{-\tau - d'}{\sqrt{2}}\right), \qquad P(\text{"no pref"}) = \Phi\!\left(\frac{\tau - d'}{\sqrt{2}}\right) - \Phi\!\left(\frac{-\tau - d'}{\sqrt{2}}\right), \qquad P(\text{"B"}) = \Phi\!\left(\frac{d' - \tau}{\sqrt{2}}\right)$$

- **Parameters:** $d'$ (default bounds $[0, 8]$ for non-negative priors, or $[-8, 8]$ when an unconstrained prior such as `Normal(0, 1.5)` is supplied) and positive threshold $\tau > 0$ (default bounds $(10^{-6}, 5]$, default prior $\text{HalfNormal}(2.0)$).
- Positive $d'$ corresponds to preference/higher intensity for **B** over **A** (matching `sensR::twoAC`).
