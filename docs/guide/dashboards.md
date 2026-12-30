# Interactive dashboards

To try all seven workflows in a browser without installing anything, open the hosted public calculator at [sensbayes.aigora.ai](https://sensbayes.aigora.ai) using built-in presets or non-confidential uploads.

For confidential studies or offline work, open sensBayes in a local browser to analyze a discrimination, ratings, or ranking study, or plan a new discrimination test. The Python and R dashboards offer the same seven workflows. Both listen on the loopback interface by default.

## Launch in Python

From a repository checkout, install the dashboard extra and run its launcher.

```bash
pip install "./python[dashboard]"
sensbayes-dashboard
```

Once the release with dashboard support is available on PyPI, use `pip install "sensbayes[dashboard]"`. The extra includes Streamlit 1.51 or newer. The launcher disables Streamlit’s first-run email prompt and usage statistics. To choose a port or keep the launcher from opening a browser, run:

```bash
sensbayes-dashboard --host 127.0.0.1 --port 8501 --no-browser
```

To run **Panel**, Bayesian **Ratings**, or a Tier 2 **Ranking** model, install a sampler. A checkout install with both Python backends is `pip install "./python[dashboard,bayes]"`.

## Launch in R

Install the package from the checkout as described in [Installation](../getting-started/installation.md#install-in-r). Then install the dashboard dependencies and start the app.

```r
install.packages(c("shiny", "bslib", "ggplot2"))
sensBayes::run_app()
```

`ggplot2` is optional. The dashboard uses base graphics when it is unavailable. For Panel, Bayesian Ratings, or Tier 2 Ranking, install [cmdstanr and CmdStan](../getting-started/installation.md#install-in-r).

```r
sensBayes::run_app(port = 8520L, host = "127.0.0.1", launch.browser = FALSE)
```

If browser launch is disabled, open the loopback URL shown by the launcher. Stop either local server with Ctrl+C.

## Analyze a study or plan one

| Tab | What you can do |
| --- | --- |
| **Compare** | Enter a protocol, trials, correct responses, and the smallest d′ that matters. Read exact frequentist tests and a confidence interval alongside the Bayesian estimate, credible interval, and chance the difference exceeds the threshold. |
| **A-not-A and similar** | Enter A-not-A, same-different, or 2-AC counts. See the d′ posterior and the mean and SD of the criterion τ. Under **Details**, inspect the joint contour and change the priors or interval level. |
| **Priors and protocols** | Compare priors or protocols, or choose **Use past tests** to compare the new result with a historical library and a safeguard. |
| **Sample size** | Compare Frequentist exact power and Bayesian assurance. Choose a goal and use **Calculate sample size** after editing inputs. If reached, the target holds from the reported size through the maximum scanned size. |
| **Panel** | Choose an example dataset or supply a CSV. With a sampler installed, use **Run panel model** and inspect the population posterior, panelist intervals, and sampling diagnostics. The data preview is available before sampling. The app shows an installation command when the sampler is missing. |
| **Ratings** | Analyze hedonic, intensity, Just-About-Right (JAR), and relative-to-reference rating scales on the d′ scale. Choose one of seven presets or paste or upload a wide or long ratings CSV. Aggregate studies preview frequentist MLE without a sampler; choose **Run ratings model** for Bayesian or hierarchical sampling. |
| **Ranking** | Compare product locations, rank probabilities, and pairwise differences. Choose a preset or paste or upload a ranking CSV. Compare the frequentist MLE and Bayesian fit for aggregate studies. Choose **Run ranking model** when Bayesian sampling is needed. |

### Read the two columns in Compare

Try **Small panel** (12 of 30 correct), **Clear difference** (24 of 30), **Large panel** (375 of 1,000), **All correct** (10 of 10), or **Below chance** (2 of 20). Each preset uses the triangle protocol, a threshold of 1, a HalfNormal(1.5) prior, and a 95% interval. Changing an input clears the preset selection.

The frequentist difference p-value is the chance of getting at least as many correct answers under guessing. The frequentist similarity p-value is the chance of getting at most that many correct answers at the threshold you set. The confidence interval comes from an exact binomial interval transformed to d′.

The Bayesian headline gives the posterior probability that d′ exceeds your threshold. **Other priors** gives the corresponding range across three HalfNormal priors. With all answers correct, the comparison chart shows the infinite frequentist estimate as a rightward arrow. The Bayesian estimate stays finite, and **Other priors** also shows the range of posterior mean d′ values.

Open **Details** to change the prior or interval level, turn on the prior overlay, or copy code that reproduces both columns. Each workflow puts its CSV export and reproducible code under **Details**. Sample-size, Panel, sampled Ratings, and sampled Ranking results stay tied to the last completed calculation or fit, with a message when current inputs differ.

## Use past tests

When the archive contains a protocol different from the current test,
the results state the equal-noise assumption. Under **Details**, set
relative perceptual noise for each protocol if you have a reason to
adjust it. For example, set Triangle to 1.00 and Tetrad to 1.20 if Tetrad
is expected to have 20% more perceptual noise. Equal settings at any
value leave the assumption in effect. A new archive resets the settings.
**Sample size** fits the history for its own protocol and reuses the
adjustment when it uses the same archive and has settings for every
required protocol. [Historical prior guide](historical-priors.md#transfer-across-protocols)


In **Priors and protocols**, select **Use past tests**. **Consistent category**
and **Prior conflict** are synthetic examples. Both start with a new Tetrad
test of 16 correct out of 31 and a threshold of 1.5. Increase the correct
count to see how disagreement with the historical library changes its
weight. In **Details**, set **Safeguard weight** to zero to compare only
**No history** and **History, no safeguard**.

Choose **Your data** to edit or upload a UTF-8 CSV. Use exactly the three
columns shown below, one study per row, up to 500 rows and 1 MB.
`total` must be between 1 and 2147483647, and `correct` must be between
zero and `total`. You can mix Triangle, Tetrad, 2-AFC, 3-AFC, Duo-trio, and
Hexad. The six preloaded rows are labeled as sample data until you replace
or edit them.

```csv
correct,total,protocol
12,30,Triangle
16,31,Tetrad
21,30,2-AFC
```

**Details** also shows a follow-up study sizing example, history diagnostics,
a preview, the model comparison CSV, and code. The [historical prior
guide](historical-priors.md) explains the model and conflict calculations.

## Compare sample sizes

For **Confirm difference** and **Confirm similarity**, the two curves
use your chosen d′ limit. The default Triangle design scans 10 through 120
trials. With expected d′ of 1.5, a limit of 0.5, and a target of 80%, it gives
99 Bayesian trials and 76 Frequentist trials. Exact binomial curves can
dip below a target after reaching it. The summary reports the smallest
size that holds through the scan, or identifies the final dip or the best
size in a scan that stays below target.

**Wrong call if d′ = δ** gives the chance of confirming the goal when the
true difference equals your limit, at each row's reported size. For an
uncertain design, Bayesian assurance averages over that prior and exact
Frequentist power uses its mean on [0, 8]. **Narrow interval** shows only
Bayesian assurance because the goal concerns posterior interval width.

Choose historical or standard analysis and design priors in **Details**.
The design choice uses the historical estimate before applying the
safeguard. The analysis choice uses the safeguarded mixture when its weight is positive.
**Your past tests** always reads the separate **Your data** CSV under **Priors
and protocols**, even when a synthetic preset is selected there. The app labels
its preloaded rows **(sample data)** until you edit or replace them.

## Analyze a ratings study

Choose from seven presets: **7-point hedonic (2 products)**, **9-point hedonic (4 products)**, **9-point sweetness intensity (3 products)**, **5-point JAR sweetness (single product)**, **5-point JAR sweetness (3 formulations)**, **5-point relative saltiness (3 products)**, and **Panelist scale usage (hierarchical)**.

Choose **Your data** to paste or upload a UTF-8 CSV up to 500 KB in either wide or long format.

- **Wide format** uses `product,<cat1>,<cat2>,...` with 2 to 11 category columns and 1 to 12 distinct products, each with positive total counts.
- **Long format** uses `product,rating[,count,weight,subject_id]` with up to 2,000 rows, 12 products, and 200 distinct subjects. Subject IDs are preserved as text, so `01`, `1`, and `NA` stay distinct. Set **Scale points (K)** explicitly when using long data; JAR and Relative-to-Reference scales require an odd `K` from 3 to 11.

```csv
product,1,2,3,4,5
Ref,2,4,8,5,3
Test,1,3,5,7,6
```

Select **Hedonic or intensity**, **Just-About-Right (JAR)**, or **Relative to reference**. Hedonic and intensity ratings share one model (see [Choose a scale type](ratings.md#choose-a-scale-type)). On hedonic or intensity scales, anchor any product at zero or choose **Mean (zero-sum)** when no product is named `mean`. On JAR and relative scales, the middle category anchors ideal or reference at zero with symmetric category boundaries, so single-product studies are identified.

Aggregate studies compute the frequentist MLE automatically with no sampler required, displaying a warning if ratings are separated or a boundary collapses. With at least two active subjects, check **Fit subject scale-usage variation** to fit hierarchical subject intercepts, or uncheck it to preview pooled aggregate MLE with an independence note. Install an optional sampler and choose **Run ratings model** to fit the Bayesian aggregate or hierarchical model. Once fitted, results, CSV exports, and reproducible code stay tied to the last completed run when inputs change.

Both views show the plain-English interpretation, product locations with the ±δ band around zero, product summary, pairwise contrasts, and category boundaries aligned by exact `(left | right)` category cut even when MLE drops empty categories. JAR and relative scales also plot the expected category profile at ideal or reference. Bayesian multi-product fits add a bar chart of the chance each product rates highest (or is closest to ideal), the pairwise superiority heatmap, convergence diagnostics, and between-subject SD when hierarchical. Open **Details** for ideal/reference proportions, subject scale-usage shifts, observed vs. predicted probabilities, the active data table, three CSV downloads, and runnable Python or R code. See the [ordered-category ratings guide](ratings.md) for model details.

## Analyze a ranking study

Try **Three-product test** or **Unanimous ranking** for a deterministic fit.
**Ennis & Ennis (2013) Table 3** uses the published four-product counts.
It starts with free dependency, as does **McKeon single gifts**.
**Subject panel (hierarchical)** starts with subject effects.

Choose **Your data** to paste or upload UTF-8 CSV with the columns
`ranking,count[,weight,subject_id]`. Use semicolons or vertical bars
within each ranking, one separator per row. Enter items from low to high
by default, or change **Rank order**. Each row must list all 2–12 distinct
items in the presented block. Counts are integers from 0 to 2147483647,
and weights are finite and nonnegative. Omit either column to use 1
for every row. Subject IDs are text, so `01` and `1` stay distinct.
The editor labels its example rows **(sample data)** until you replace
or edit them.

```csv
ranking,count,weight,subject_id
A;B;C,8,1,01
B;A;C,3,1,01
B;C;A,4,1,02
```

Use 1–2,000 rows within 1 MB. After zero-mass rows are dropped, the app
allows up to 20 products, an effective count of at most 10¹⁵, and up to
50,000 predicted permutations across blocks of up to eight items. It
caps the normalizer at 250,000 dynamic-programming transitions across
active blocks, or across subject and block pairs in a hierarchical fit.

Two or three products with equal dependency and no subject effects use
automatic Tier 1 quadrature. The app caches repeated fits. Large counts
or wide priors can take longer. Tier 2 covers larger studies, free
dependency, and hierarchical models. Free dependency requires equal
block sizes of at least three, and hierarchical ranking requires at
least two active subjects. Install a sampler if prompted, set 2–5,000
draws per chain under **Sampling**, and select **Run ranking model**.
**Compare with frequentist MLE** is on by default for aggregate studies.
Tier 1 displays confidence intervals alongside posterior intervals. For
aggregate Tier 2 studies such as **McKeon single gifts**, the MLE is
available before sampling, including on installations without a sampler.
A separation or boundary message explains why the MLE intervals are unavailable.

When valid Tier 2 inputs change, the displayed results, CSV downloads, and
code stay tied to the last fit and its saved reference and interval level.
The comparison toggle can show or hide the MLE for a saved aggregate fit.
For a saved hierarchical fit, run an aggregate model to compare it with MLE.
Pooling repeated rankings in an aggregate fit treats observations from the
same subject as independent when computing MLE standard errors and p-values.
The fit time grows with the block size. On the [12-item benchmark](benchmarks.md#ranking-mle-checks),
R took about 0.6 seconds with Equal dependency and 33 seconds with Free
dependency, including the boundary checks.

The Bayesian view shows the **Rank probabilities** heatmap. Both the Bayesian
view and the standalone Tier 2 MLE show product intervals, plus rank
thresholds and adjacent correlations for Free dependency. The between-subject
SD appears for hierarchical fits. Open **Details** for pairwise contrasts,
applicable likelihood ratio tests, top predicted rankings for blocks of up
to eight items, and **Active data**. The section includes two CSV downloads
and reproducible Python or R code. Fitted hierarchical models also show
subject estimates here.
See the [ranking guide](ranking.md) for the model and quadrature details.

## Hierarchical CSV

Supply `correct` and `total` columns. Counts must be integers with `0 <= correct <= total <= 2147483647` and `total > 0`. Include 2–2,000 rows and keep the file or pasted text within 1 MB.

```csv
correct,total,panelist_id,session_id
7,12,01,S1
8,12,01,S2
6,12,02,S1
9,12,02,S2
```

`panelist_id` is optional. Without it, the model treats each row as a separate panelist. The optional random-effect columns are `session_id`, `batch_id` and `product_pair`. Supplied panelist IDs and enabled random-effect columns require nonblank values and at least two distinct levels. IDs are read as text, so `01`, `1` and `NA` remain distinct. IDs cannot contain line breaks. Use unique column names. Exported CSV prefixes potential spreadsheet formulas in text cells with an apostrophe.
