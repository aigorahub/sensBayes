
functions {
  real block_log_z(
      array[] matrix log_edge, int t, int first_layer, int n_states,
      array[] int layer_start, array[] int layer_end,
      array[] int state_edge_start, array[] int state_edge_end,
      array[] int edge_prev_state, array[] int edge_u, array[] int edge_v,
      int final_start, int final_end) {
    int state_base = layer_start[first_layer] - t - 1;
    vector[n_states] dp = rep_vector(0, n_states);
    for (j in 1:(t - 1)) {
      int layer = first_layer + j - 1;
      for (state in layer_start[layer]:layer_end[layer]) {
        vector[j] terms;
        for (k in state_edge_start[state]:state_edge_end[state]) {
          terms[k - state_edge_start[state] + 1] =
             dp[edge_prev_state[k] - state_base] + log_edge[j][edge_u[k], edge_v[k]];
        }
        dp[state - state_base] = log_sum_exp(terms);
      }
    }
    return log_sum_exp(dp[(final_start - state_base):(final_end - state_base)]);
  }
}
data {
  int<lower=2> M;
  matrix[M, M-1] Q;
  real<lower=0> prior_scale;
  real<lower=0> sigma_scale;
  int<lower=0, upper=1> free_dependency;
  int<lower=1> delta_dim;
  real<lower=0> concentration;
  int<lower=1> S;
  int<lower=1> K_sizes;
  array[K_sizes] int<lower=2, upper=12> block_t;
  int<lower=1> n_states_total;
  int<lower=1> n_edges_total;
  int<lower=1> n_layers_total;
  array[K_sizes] int<lower=1> size_n_states;
  array[K_sizes] int<lower=1> size_layer_offset;
  array[n_layers_total] int<lower=1> layer_start;
  array[n_layers_total] int<lower=1> layer_end;
  array[n_states_total] int<lower=1> state_edge_start;
  array[n_states_total] int<lower=0> state_edge_end;
  array[n_edges_total] int<lower=1> edge_prev_state;
  array[n_edges_total] int<lower=1> edge_u;
  array[n_edges_total] int<lower=1> edge_v;
  array[K_sizes] int<lower=1> size_final_start;
  array[K_sizes] int<lower=1> size_final_end;
  int<lower=1> G;
  array[G] int<lower=1, upper=K_sizes> block_size_idx;
  vector<lower=0>[G] block_weight;
  array[G] int<lower=1, upper=S> block_subject;
  int<lower=1> n_items_total;
  array[n_items_total] int<lower=1, upper=M> block_items;
  array[G] int<lower=1> block_item_offset;
  array[G] int<lower=1> block_obs_start;
  array[G] int<lower=0> block_obs_end;
  int<lower=0> E_obs;
  array[E_obs] int<lower=1> obs_step;
  array[E_obs] int<lower=1> obs_u;
  array[E_obs] int<lower=1> obs_v;
  vector<lower=0>[E_obs] obs_weight;
}
parameters {
  vector[M-1] z_pop;
  simplex[delta_dim] delta;
  matrix[S,M-1] z_subject;
  real<lower=0> tau_mu;
}
model {
  vector[M] mu_pop = Q * z_pop;
  z_pop ~ normal(0, prior_scale / sqrt(2.0));
  to_vector(z_subject) ~ std_normal();
  tau_mu ~ normal(0, sigma_scale);
  if (free_dependency == 1) {
    delta ~ dirichlet(rep_vector(concentration, delta_dim));
  }
  for (g in 1:G) {
    int s = block_size_idx[g];
    int t = block_t[s];
    vector[t] local_mu;
    array[t-1] matrix[t,t] log_edge;
    vector[M] mu = mu_pop + (tau_mu / sqrt(2.0)) * Q * z_subject[block_subject[g]]';
    for (i in 1:t) {
      local_mu[i] = mu[block_items[block_item_offset[g] + i - 1]];
    }
    for (j in 1:(t-1)) {
      real d = free_dependency == 1 ? delta[j] : 1.0 / (t-1);
      real denom = sqrt(2 * d + 1e-30);
      for (u in 1:t) {
        for (v in 1:t) {
          log_edge[j][u,v] = std_normal_lcdf((local_mu[v] - local_mu[u]) / denom);
        }
      }
    }
    target += -block_weight[g] * block_log_z(
      log_edge, t, size_layer_offset[s], size_n_states[s], layer_start,
      layer_end, state_edge_start, state_edge_end, edge_prev_state, edge_u, edge_v,
      size_final_start[s], size_final_end[s]
    );
    if (block_obs_start[g] <= block_obs_end[g]) {
      for (obs in block_obs_start[g]:block_obs_end[g]) {
        target += obs_weight[obs] * log_edge[obs_step[obs]][obs_u[obs], obs_v[obs]];
      }
    }
  }
}
