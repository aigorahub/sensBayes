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

  real psi_protocol(
      real d, int proto_id, vector coeffs, real dom_lo, real dom_hi,
      real p_guess, real p_max, real tail_rate) {
    if (proto_id == 1) return psi_2afc(d);
    if (proto_id == 2) return psi_duotrio(d);
    return psi_chebyshev(d, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate);
  }

  real log1m_psi_protocol(
      real d, int proto_id, vector coeffs, real dom_lo, real dom_hi,
      real p_guess, real p_max, real tail_rate) {
    if (proto_id == 1) return log1m_psi_2afc(d);
    if (proto_id == 2) return log1m_psi_duotrio(d);
    return log1m_psi_chebyshev(d, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate);
  }
}

data {
  int<lower=0> k;
  int<lower=1> n;
  int<lower=1, upper=3> proto_id;
  int<lower=1> N_coeffs;
  vector[N_coeffs] coeffs;
  real dom_lo;
  real dom_hi;
  real<lower=0, upper=1> p_guess;
  real<lower=0, upper=1> p_max;
  real<lower=0> tail_rate;
  real<lower=0> prior_scale;
}

parameters {
  // Match Tier 1 quadrature's exact [0, 8] truncated HalfNormal(prior_scale) support.
  real<lower=0, upper=8> d_prime;
}

model {
  d_prime ~ normal(0.0, prior_scale);
  real p = psi_protocol(d_prime, proto_id, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate);
  real log1m_p = log1m_psi_protocol(d_prime, proto_id, coeffs, dom_lo, dom_hi, p_guess, p_max, tail_rate);
  target += lchoose(n, k);
  if (k > 0) {
    target += k * log(fmax(p, 1e-300));
  }
  if (n - k > 0) {
    target += (n - k) * log1m_p;
  }
}
