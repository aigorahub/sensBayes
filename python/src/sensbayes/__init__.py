"""sensBayes: Bayesian Thurstonian models for sensory science.

Public API:
- ``discrim_bayes``: Tier 1 exact mode-centered adaptive quadrature (zero MCMC deps)
- ``hierarchical_discrim``: Tier 2 hierarchical panelist models (lazy PyMC / NumPyro)
- ``ratings_mle``, ``ratings_bayes``, ``hierarchical_ratings_bayes``:
  Thurstonian ordered-category ratings (standard and JAR/relative scales)
- ``ranking_mle``, ``ranking_bayes``, ``hierarchical_ranking_bayes``:
  Thurstonian ranking with rank-induced dependencies
- ``assurance``: Bayesian assurance and credible-interval-width sample size planning
- ``Prior``, ``HalfNormal``, ``Normal``, ``TruncatedNormal``, ``Uniform``,
  ``MixturePrior``
- ``BayesDiscrimResult``, ``AssuranceResult``, ``BayesRatingsResult``,
  ``FrequentistRatingsResult``, ``BayesRankingResult``, ``FrequentistRankingResult``

No MCMC libraries (``pymc``, ``pytensor``, ``nutpie``, ``numpyro``, ``jax``, ``arviz``)
are imported at package import time.
"""

from sensbayes.assurance import AssuranceResult, assurance
from sensbayes.grid import discrim_bayes
from sensbayes.hierarchical import hierarchical_discrim
from sensbayes.historical import (
    HistoricalPriorResult,
    PriorConflictResult,
    PriorESSResult,
    ProtocolNoiseResult,
    asymptotic_isopower_limit,
    compare_protocols,
    evaluate_conflict,
    isopower_threshold,
    prior_ess,
    prior_from_history,
)
from sensbayes.interpret import interpret
from sensbayes.priors import (
    HalfNormal,
    MixturePrior,
    Normal,
    Prior,
    TruncatedNormal,
    Uniform,
)
from sensbayes.ranking import (
    BayesRankingResult,
    FrequentistRankingResult,
    ennis2013_table3,
    hierarchical_ranking_bayes,
    mckeon_gifts,
    ranking_bayes,
    ranking_log_z,
    ranking_mle,
    ranking_probs,
)
from sensbayes.ratings import (
    BayesRatingsResult,
    FrequentistRatingsResult,
    hierarchical_ratings_bayes,
    ratings_bayes,
    ratings_mle,
)
from sensbayes.results import BayesDiscrimResult
from sensbayes.surrogates import get_surrogate_spec, log1m_psi, psi

__version__ = "0.4.1"

__all__ = [
    "__version__",
    "Prior",
    "MixturePrior",
    "HalfNormal",
    "Normal",
    "TruncatedNormal",
    "Uniform",
    "BayesDiscrimResult",
    "AssuranceResult",
    "discrim_bayes",
    "psi",
    "log1m_psi",
    "get_surrogate_spec",
    "hierarchical_discrim",
    "assurance",
    "interpret",
    "HistoricalPriorResult",
    "PriorConflictResult",
    "PriorESSResult",
    "ProtocolNoiseResult",
    "compare_protocols",
    "isopower_threshold",
    "asymptotic_isopower_limit",
    "prior_from_history",
    "prior_ess",
    "evaluate_conflict",
    "BayesRankingResult",
    "FrequentistRankingResult",
    "ranking_log_z",
    "ranking_mle",
    "ranking_probs",
    "ranking_bayes",
    "hierarchical_ranking_bayes",
    "ennis2013_table3",
    "mckeon_gifts",
    "BayesRatingsResult",
    "FrequentistRatingsResult",
    "ratings_mle",
    "ratings_bayes",
    "hierarchical_ratings_bayes",
]
