"""sensBayes: Bayesian Thurstonian models for sensory discrimination.

Public API:
- ``discrim_bayes``: Tier 1 exact mode-centered adaptive quadrature (zero MCMC deps)
- ``hierarchical_discrim``: Tier 2 hierarchical panelist models (lazy PyMC / NumPyro)
- ``assurance``: Bayesian assurance and credible-interval-width sample size planning
- ``Prior`` (plus ``HalfNormal``, ``Normal``, ``TruncatedNormal``, ``Uniform``)
- ``BayesDiscrimResult``, ``AssuranceResult``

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
    evaluate_conflict,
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

__version__ = "0.2.0"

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
