functions {
  real log_phi_diff(real lo, real hi) {
    if (lo >= 0.0) {
      return log_diff_exp(std_normal_lcdf(-lo), std_normal_lcdf(-hi));
    } else if (hi <= 0.0) {
      return log_diff_exp(std_normal_lcdf(hi), std_normal_lcdf(lo));
    } else {
      real tail_sum = std_normal_cdf(-hi) + std_normal_cdf(lo);
      if (tail_sum < 0.5) {
        return log1m(tail_sum);
      } else {
        return log(0.5 * (erf(hi * inv_sqrt(2.0)) + erf(-lo * inv_sqrt(2.0))));
      }
    }
  }
}
data {
  int<lower=1> P;
  int<lower=2> K;
  int<lower=2> S;
  int<lower=0, upper=1> is_relative;
  int<lower=0> n_z;
  int<lower=0> n_delta_rel;
  int<lower=0> n_tau_std;
  int<lower=0> n_tau_pos;
  matrix[P, n_z] Q;
  real<lower=0> dprime_scale;
  real<lower=0> tau_scale;
  real<lower=0> sigma_scale;
  int<lower=1> E_obs;
  array[E_obs] int<lower=1, upper=S> obs_subj;
  array[E_obs] int<lower=1, upper=P> obs_prod;
  array[E_obs] int<lower=1, upper=K> obs_cat;
  vector<lower=0>[E_obs] obs_mass;
}
parameters {
  vector[n_z] z;
  ordered[n_tau_std] tau;
  vector[n_delta_rel] delta_rel;
  positive_ordered[n_tau_pos] tau_pos;
  real<lower=0> tau_subject;
  vector[S] z_subject;
}
model {
  vector[P] deltas;
  vector[K - 1] bounds;
  vector[S] u_subject = tau_subject * z_subject;
  real inv_sigma = is_relative == 1 ? inv_sqrt(2.0) : 1.0;

  tau_subject ~ normal(0, sigma_scale);
  z_subject ~ std_normal();

  if (is_relative == 0) {
    z ~ normal(0, dprime_scale * inv_sqrt(2.0));
    tau ~ normal(0, tau_scale);
    deltas = Q * z;
    bounds = tau;
  } else {
    delta_rel ~ normal(0, dprime_scale);
    tau_pos ~ normal(0, tau_scale);
    deltas = delta_rel;
    for (j in 1:n_tau_pos) {
      bounds[j] = -tau_pos[n_tau_pos - j + 1];
      bounds[n_tau_pos + j] = tau_pos[j];
    }
  }

  for (e in 1:E_obs) {
    real eta = deltas[obs_prod[e]] + u_subject[obs_subj[e]];
    int c = obs_cat[e];
    real lp;
    if (c == 1) {
      lp = std_normal_lcdf((bounds[1] - eta) * inv_sigma);
    } else if (c == K) {
      lp = std_normal_lcdf((eta - bounds[K - 1]) * inv_sigma);
    } else {
      lp = log_phi_diff(
        (bounds[c - 1] - eta) * inv_sigma,
        (bounds[c] - eta) * inv_sigma
      );
    }
    target += obs_mass[e] * lp;
  }
}
