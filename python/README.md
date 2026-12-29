# sensbayes

Bayesian Thurstonian models for sensory discrimination, historical borrowing,
and ranking in Python. Fit individual studies with adaptive quadrature,
compare Bayesian and frequentist ranking models, or run hierarchical panelist
models with PyMC or NumPyro.

## Start with your study

After installing the dashboard extra, enter `sensbayes-dashboard` in a terminal.
For R and Shiny, the other launcher is `sensBayes::run_app()`.
[Dashboard guide](https://aigorahub.github.io/sensBayes/guide/dashboards/)

If you use an assistant, share [llms.txt](https://aigorahub.github.io/sensBayes/llms.txt)
or the [agent skill](https://raw.githubusercontent.com/aigorahub/sensBayes/main/skills/sensbayes/SKILL.md).
Explain what assessors did and agree on an action standard before reading the result.

```python
from sensbayes import discrim_bayes, interpret

fit = discrim_bayes(18, 30, method="triangle")
print(interpret(fit, delta=1.0))
```

## Install

```bash
pip install sensbayes
pip install "sensbayes[bayes]"
pip install "sensbayes[dashboard]"
```

You can also install directly from GitHub or a local checkout:

```bash
pip install "git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"
pip install "sensbayes[bayes] @ git+https://github.com/aigorahub/sensBayes.git#subdirectory=python"
```

Core installation supports exact quadrature across one- and multidimensional
discrimination protocols (`dim = 1, 2, 3` for Tetrad, Triangle, Duo-Trio, and
Same-Different), posterior summaries, historical meta-analytic-predictive (MAP)
borrowing, ranking, and Bayesian sample-size planning.
[Protocol rules and multidimensional models](https://aigorahub.github.io/sensBayes/guide/protocols/#equal-covariance-sensory-dimensions)

```python
from sensbayes import discrim_bayes

fit = discrim_bayes(18, 30, method="triangle")
print(fit.summary())

# Equal-covariance multidimensional discrimination (dim = 2 or 3)
fit_2d = discrim_bayes(20, 30, method="tetrad", dim=2)
print(fit_2d.summary())
```

## Bayesian ranking

```python
from sensbayes import ranking_bayes

fit = ranking_bayes(
    [("A", "B", "C"), ("A", "C", "B"), ("B", "A", "C")],
    counts=[16, 8, 4],
    delta=0.5,
)
print(fit.pairwise_summary)
```

Rows run from lowest to highest by default. The model supports incomplete blocks and weighted soft rankings. Use `hierarchical_ranking_bayes()` for subject-level variation, with optional PyMC or NumPyro backends. Use `ranking_mle()` for aggregate maximum likelihood estimates and confidence intervals. [Ranking guide](https://aigorahub.github.io/sensBayes/guide/ranking/)

## Local dashboard

Install the dashboard extra and launch sensBayes.

```bash
pip install "sensbayes[dashboard]"
sensbayes-dashboard
```

Open **Compare** to see exact frequentist tests and a confidence interval alongside the Bayesian estimate and the chance that d′ exceeds your threshold. The five presets range from all correct to below chance. **Details** includes code that reproduces both columns.

Use **A-not-A and similar** for A-not-A, same-different, or 2-AC counts. In **Priors and protocols**, choose **Use past tests** to compare an updated fit with one based on the new test alone. **Sample size** compares exact Frequentist power and Bayesian assurance. Add the `bayes` extra to run hierarchical fits from **Panel**, Bayesian models in **Ratings**, or Tier 2 in **Ranking**.

**Ratings** covers standard ordered, Just-About-Right (JAR), and Relative-to-Reference scales with five presets and a paste or upload editor for wide (`product,<cat1>,...`) or long (`product,rating[,count,weight,subject_id]`) CSVs. Aggregate studies preview the frequentist MLE with no sampler installed; install `sensbayes[bayes]` and choose **Run ratings model** for Bayesian aggregate or hierarchical subject scale-usage fits. [Dashboard guide and CSV limits](https://aigorahub.github.io/sensBayes/guide/dashboards/#analyze-a-ratings-study)

**Ranking** has five presets and a paste or upload editor for
`ranking,count[,weight,subject_id]` CSVs. It automatically fits
two- and three-product aggregate studies with equal dependency.
For larger, free-dependency, or hierarchical studies, select a sampler
and choose **Run ranking model**. With **Compare with frequentist MLE** on, aggregate studies show the MLE before sampling. Inspect product intervals and rank
probabilities, then open **Details** for CSV exports and reproducible
Python code. [Dashboard guide and CSV limits](https://aigorahub.github.io/sensBayes/guide/dashboards/#analyze-a-ranking-study) ·
[Quadrature updates for wide priors and large counts](https://aigorahub.github.io/sensBayes/guide/ranking/#tier-1-quadrature-with-wide-priors-and-large-counts)

For code workflows, combine priors with `Prior.mixture()`. Use `prior_from_history()` to fit a prior from past tests, `history.evaluate_conflict()` to check the new result, and `prior_ess()` to estimate the trial-equivalent size. [Historical prior guide](https://aigorahub.github.io/sensBayes/guide/historical-priors/)

[Documentation](https://aigorahub.github.io/sensBayes/) ·
[Source](https://github.com/aigorahub/sensBayes) ·
[Benchmarks](https://aigorahub.github.io/sensBayes/guide/benchmarks/)
