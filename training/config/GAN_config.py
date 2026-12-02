# ReMWGAN-FM v2 configuration.
# Every v2 change has a switch so its effect can be measured on its own (ablation).
# Setting all switches to their "v1" value reproduces the v1 method.

epochs: int = 2000
batch_size: int = 128
z_size: int = 128

g_lr: float = 2e-4
g_loopNo: int = 1          # t_g in Algorithm 1 (v1 ignored this setting and always used 1)

cd_lr: float = 2e-4
cd_loopNo: int = 5         # t_d in Algorithm 1

# Adam betas (v1 code values; the paper's "0.555 / 0.999" was a typo)
betas: tuple = (0.5, 0.9)
# Learning-rate schedule: halve at these epochs (v1 behaviour, now documented)
lr_milestones: tuple = (1000, 1500)
lr_gamma: float = 0.5

# Loss weights (paper Eq. 3 and generator objective)
lambda_adv: float = 1.0
lambda_cls: float = 1.0
lambda_fm: float = 70.0
gp_gamma: float = 10.0     # gamma in Eq. 1
lambda_base: float = 0.1   # w_k = lambda_base * log(1 + n_max / n_k)

# --- Gap 1: class-imbalance-aware classification loss (paper Sec. IV-C) -------
# 'paper' : L_C = -(1/m) * sum_i w_{y_i} * log p_{i,y_i}   (w_k scales the loss)   [v2]
# 'legacy': torch weighted-mean CE; weights cancel in single-class batches        [v1]
class_reweighting: str = 'paper'

# --- Gap 2: dynamic class weights (paper calls w_k "dynamic") ------------------
# w_k(t) = lambda_base * log(1 + n_max/n_k) * (1 + dyn_beta * e_k(t))
# e_k(t) = error rate of the classifier head C on real samples of class k,
#          re-measured every dyn_interval epochs and smoothed with an EMA.
dynamic_weights: bool = True          # v1: False (static weights)
dyn_interval: int = 50
dyn_beta: float = 1.0
dyn_ema: float = 0.5
dyn_eval_samples: int = 512

# --- Gap 3: spectral normalization on ALL layers of D/C (paper Sec. IV-F) -----
spectral_norm_heads: bool = True      # v1: False (backbone only)

# --- Gap 4: feature matching that also matches the spread (diversity claim) ---
# 'mean'      : ||mu_r - mu_f||^2                          [v1, paper Eq. 2]
# 'mean_std'  : ||mu_r - mu_f||^2 + ||sigma_r - sigma_f||^2 [v2]
fm_mode: str = 'mean_std'

# --- Gap 5: realistic mixed-type output -----------------------------------------
# Round generated values of binary / one-hot columns (exactly 0/1 in real data).
round_binary_features: bool = True    # v1: False
