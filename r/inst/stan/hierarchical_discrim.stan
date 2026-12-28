functions {
  real psi_2afc(real d) {
    if (d <= 0.0) return 0.5;
    return fmin(fmax(std_normal_cdf(d * inv_sqrt(2.0)), 0.5), 1.0);
  }

  real log1m_psi_2afc(real d) {
    if (d <= 0.0) return log(0.5);
    return std_normal_lcdf(-d * inv_sqrt(2.0));
  }

  real psi_duotrio(real d) {
    if (d <= 0.0) return 0.5;
    real p2 = std_normal_cdf(d * inv_sqrt(2.0));
    real p6 = std_normal_cdf(d * inv_sqrt(6.0));
    return fmin(fmax(1.0 - p2 - p6 + 2.0 * p2 * p6, 0.5), 1.0);
  }

  real log1m_psi_duotrio(real d) {
    if (d <= 0.0) return log(0.5);
    if (d == positive_infinity()) return negative_infinity();
    real z2 = d * inv_sqrt(2.0);
    real z6 = d * inv_sqrt(6.0);
    real lt1 = std_normal_lcdf(z2) + std_normal_lcdf(-z6);
    real lt2 = std_normal_lcdf(-z2) + std_normal_lcdf(z6);
    return log_sum_exp(lt1, lt2);
  }

  real clenshaw_eval(real d, vector coeffs, real dom_lo, real dom_hi) {
    int K = num_elements(coeffs);
    real t = (2.0 * d - (dom_lo + dom_hi)) / (dom_hi - dom_lo);
    real b_next = 0.0;
    real b_next2 = 0.0;
    for (idx in 0:(K - 2)) {
      int k = K - idx;
      real b_cur = coeffs[k] + 2.0 * t * b_next - b_next2;
      b_next2 = b_next;
      b_next = b_cur;
    }
    return coeffs[1] + t * b_next - b_next2;
  }

  real psi_chebyshev(
      real d, vector coeffs, real dom_lo, real dom_hi,
      real p_guess, real p_max, real tail_rate) {
    if (d <= 0.0) return p_guess;
    if (d <= dom_hi) {
      real p = clenshaw_eval(d, coeffs, dom_lo, dom_hi);
      return fmin(fmax(p, p_guess), 1.0);
    }
    real p_tail = 1.0 - (1.0 - p_max) * exp(-tail_rate * (d - dom_hi));
    return fmin(fmax(p_tail, p_guess), 1.0);
  }

  real log1m_psi_chebyshev(
      real d, vector coeffs, real dom_lo, real dom_hi,
      real p_guess, real p_max, real tail_rate) {
    if (d <= 0.0) return log1m(p_guess);
    if (d <= dom_hi) {
      real p = clenshaw_eval(d, coeffs, dom_lo, dom_hi);
      return log(fmax(1.0 - p, 1e-15));
    }
    return log1m(p_max) - tail_rate * (d - dom_hi);
  }

  real log1m_psi_multidimensional(
      real d, vector coeffs, real dom_lo, real dom_hi,
      real p_guess, real log_q_max, real tail_rate) {
    if (d <= 0.0) return log1m(p_guess);
    if (d <= dom_hi) return fmin(log1m(p_guess), clenshaw_eval(d, coeffs, dom_lo, dom_hi));
    return log_q_max - tail_rate * (d - dom_hi);
  }

  real psi_protocol(
      real d, int proto_id, vector coeffs, real dom_lo, real dom_hi,
      real p_guess, real p_max, real tail_rate, real log_q_max) {
    if (proto_id == 1) return psi_2afc(d);
    if (proto_id == 2) return psi_duotrio(d);
    if (proto_id == 4)
      return -expm1(log1m_psi_multidimensional(d, coeffs, dom_lo, dom_hi, p_guess, log_q_max, tail_rate));
    return psi_chebyshev(d, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate);
  }

  real log1m_psi_protocol(
      real d, int proto_id, vector coeffs, real dom_lo, real dom_hi,
      real p_guess, real p_max, real tail_rate, real log_q_max) {
    if (proto_id == 1) return log1m_psi_2afc(d);
    if (proto_id == 2) return log1m_psi_duotrio(d);
    if (proto_id == 4)
      return log1m_psi_multidimensional(d, coeffs, dom_lo, dom_hi, p_guess, log_q_max, tail_rate);
    return log1m_psi_chebyshev(d, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate);
  }
}

data {
  int<lower=1> N;
  int<lower=1> P;
  array[N] int<lower=0> k;
  array[N] int<lower=1> n;
  array[N] int<lower=1, upper=P> panelist;

  // Protocol specification: 1 = twoafc, 2 = duotrio, 3 = Chebyshev surrogate
  int<lower=1, upper=4> proto_id;
  int<lower=1> N_coeffs;
  vector[N_coeffs] coeffs;
  real dom_lo;
  real dom_hi;
  real<lower=0, upper=1> p_guess;
  real<lower=0, upper=1> p_max;
  real<upper=0> log_q_max;
  real<lower=0> tail_rate;

  // Default: unconstrained Normal(0, 1.5), with parameters supplied in data.
  // A nonnegative latent mean is used only when HalfNormal is requested.
  int<lower=0, upper=1> mu_is_nonneg;
  real mu_prior_loc;
  real<lower=0> mu_prior_scale;
  real<lower=0> sigma_prior_scale;
  real<lower=0> re_prior_scale;

  // Optional additional random effects (0 levels when unused)
  int<lower=0> N_session;
  array[N] int<lower=1> session_idx;
  int<lower=0> N_batch;
  array[N] int<lower=1> batch_idx;
  int<lower=0> N_product_pair;
  array[N] int<lower=1> product_pair_idx;
}

parameters {
  vector<lower=0>[mu_is_nonneg == 1 ? 1 : 0] mu_dprime_pos;
  vector[mu_is_nonneg == 0 ? 1 : 0] mu_dprime_free;
  real<lower=0> sigma_dprime;
  vector[P] z_panelist;

  vector<lower=0>[N_session > 0 ? 1 : 0] sigma_session;
  vector[N_session] z_session;

  vector<lower=0>[N_batch > 0 ? 1 : 0] sigma_batch;
  vector[N_batch] z_batch;

  vector<lower=0>[N_product_pair > 0 ? 1 : 0] sigma_product_pair;
  vector[N_product_pair] z_product_pair;
}

transformed parameters {
  real mu_dprime = (mu_is_nonneg == 1) ? mu_dprime_pos[1] : mu_dprime_free[1];
  real<lower=0> dprime_pop = log1p_exp(mu_dprime);
  vector<lower=0>[P] dprime_panelist = log1p_exp(mu_dprime + sigma_dprime * z_panelist);
}

model {
  if (mu_is_nonneg == 1) {
    mu_dprime_pos[1] ~ normal(0.0, mu_prior_scale);
  } else {
    mu_dprime_free[1] ~ normal(mu_prior_loc, mu_prior_scale);
  }
  sigma_dprime ~ normal(0.0, sigma_prior_scale);
  z_panelist ~ std_normal();

  vector[N] eta = mu_dprime + sigma_dprime * z_panelist[panelist];
  if (N_session > 0) {
    sigma_session[1] ~ normal(0.0, re_prior_scale);
    z_session ~ std_normal();
    eta += sigma_session[1] * z_session[session_idx];
  }
  if (N_batch > 0) {
    sigma_batch[1] ~ normal(0.0, re_prior_scale);
    z_batch ~ std_normal();
    eta += sigma_batch[1] * z_batch[batch_idx];
  }
  if (N_product_pair > 0) {
    sigma_product_pair[1] ~ normal(0.0, re_prior_scale);
    z_product_pair ~ std_normal();
    eta += sigma_product_pair[1] * z_product_pair[product_pair_idx];
  }

  for (j in 1:N) {
    real d_j = log1p_exp(eta[j]);
    real p = psi_protocol(d_j, proto_id, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate, log_q_max);
    real log1m_p = log1m_psi_protocol(d_j, proto_id, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate, log_q_max);
    target += lchoose(n[j], k[j]);
    if (k[j] > 0) {
      target += k[j] * log(fmax(p, 1e-300));
    }
    if (n[j] - k[j] > 0) {
      target += (n[j] - k[j]) * log1m_p;
    }
  }
}
