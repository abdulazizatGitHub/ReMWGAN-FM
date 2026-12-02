"""
ReMWGAN-FM v2: Reweighted Multi-Generator Wasserstein GAN with Feature Matching.

Changes from v1 (each switchable in training/config/GAN_config.py):
  Gap 1  class-weighted loss implemented as the paper's equation (w_k really scales L_C)
  Gap 2  dynamic class weights  w_k(t) = w_k * (1 + beta * e_k(t))
  Gap 3  spectral normalization on all D/C layers (see models/cd_model.py)
  Gap 4  feature matching on mean AND standard deviation of F(x)
  Gap 5  binary / one-hot output columns rounded to {0, 1}
  Gap 6  hyper-parameters read from config; t_g (g_loopNo) honoured
Speed-ups that do not change the method:
  - class split with boolean masks instead of repeated torch.cat
  - batched qualified-sample generation with the exact same accept rule
"""
import math
import random

import torch
from torch.nn.functional import cross_entropy, mse_loss
from torch.optim.lr_scheduler import MultiStepLR

from training import config, datasets, models
from scripts.visualize_gan_output import plot_class_tsne
from training.tracker import TrainingTracker


class ReMWGANFM:
    def __init__(self):
        cfg = config.GAN_config
        self.generators = [
            models.GeneratorModel(cfg.z_size, datasets.feature_num).to(config.device)
            for _ in range(datasets.label_num)
        ]
        self.cd = models.CDModel(datasets.feature_num, datasets.label_num).to(config.device)
        self.samples = dict()
        self.tracker = TrainingTracker()

        # Loss weights (paper Eq. 3 / generator objective)
        self.lambda_adv = cfg.lambda_adv
        self.lambda_cls = cfg.lambda_cls
        self.lambda_fm = cfg.lambda_fm
        self.gp_gamma = cfg.gp_gamma

        # Base class weights  w_k = lambda_base * log(1 + n_max / n_k)
        class_counts = torch.bincount(datasets.tr_labels, minlength=datasets.label_num)
        max_count = class_counts.max()
        self.ir_ratios = {i: (max_count / count).item() for i, count in enumerate(class_counts)}
        self.lambda_base = cfg.lambda_base
        self.base_class_weights = torch.tensor([
            self.lambda_base * math.log(1 + self.ir_ratios[i])
            for i in range(len(class_counts))
        ], dtype=torch.float32, device=config.device)
        self.class_weights = self.base_class_weights.clone()   # w_k(t), updated if dynamic
        self.class_error = torch.zeros_like(self.base_class_weights)  # EMA of e_k(t)

        # Gap 5: columns that are binary (exactly 0/1) in the real training data
        tr = datasets.tr_samples
        self.binary_mask = ((tr == 0) | (tr == 1)).all(dim=0).to(config.device)

    # ------------------------------------------------------------------ losses
    def classification_loss(self, logits, labels):
        """Gap 1. Paper: L_C = -(1/m) sum_i sum_k w_k y_ik log p_ik."""
        if config.GAN_config.class_reweighting == 'paper':
            per_sample = cross_entropy(logits, labels, reduction='none')
            return (self.class_weights[labels] * per_sample).mean()
        # v1 behaviour: weighted mean, cancels for single-class batches
        return cross_entropy(logits, labels, weight=self.class_weights)

    def feature_matching_loss(self, fake_features, real_features):
        """Gap 4. v1: ||mu_r - mu_f||^2 ; v2: + ||sigma_r - sigma_f||^2 (MSE keeps v1 scaling)."""
        loss = mse_loss(fake_features.mean(dim=0), real_features.mean(dim=0))
        if config.GAN_config.fm_mode == 'mean_std':
            loss = loss + mse_loss(fake_features.std(dim=0), real_features.std(dim=0))
        return loss

    def gradient_penalty(self, real_samples, fake_samples):
        alpha = torch.rand(real_samples.size(0), 1, device=config.device)
        interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
        d_interpolates, _ = self.cd(interpolates)
        grad_outputs = torch.ones(d_interpolates.size(), device=config.device, requires_grad=False)
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=grad_outputs,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        gradients = gradients.view(gradients.size(0), -1)
        return ((gradients.norm(2, dim=1) - 1) ** 2).mean()

    # --------------------------------------------------------- dynamic weights
    @torch.no_grad()
    def update_dynamic_weights(self, epoch):
        """Gap 2. w_k(t) = w_k * (1 + beta * e_k(t)), e_k = EMA of C's error on real class-k samples."""
        cfg = config.GAN_config
        self.cd.eval()
        errors = []
        for k in range(datasets.label_num):
            x = self.get_target_samples(k, cfg.dyn_eval_samples)
            pred = self.cd(x)[1].argmax(1)
            errors.append((pred != k).float().mean())
        self.cd.train()
        e = torch.stack(errors)
        self.class_error = cfg.dyn_ema * self.class_error + (1 - cfg.dyn_ema) * e
        self.class_weights = self.base_class_weights * (1 + cfg.dyn_beta * self.class_error)
        self.tracker.logger.info(
            f"Epoch {epoch}: dynamic weights w_k = {[round(v, 4) for v in self.class_weights.tolist()]} "
            f"(error e_k = {[round(v, 3) for v in e.tolist()]})"
        )

    # ------------------------------------------------------------------ train
    def fit(self, dataset):
        cfg = config.GAN_config
        self.cd.train()
        for g in self.generators:
            g.train()
        self.divideSamples(dataset)
        cd_optimizer = torch.optim.Adam(self.cd.parameters(), lr=cfg.cd_lr, betas=cfg.betas)
        g_optimizers = [torch.optim.Adam(g.parameters(), lr=cfg.g_lr, betas=cfg.betas) for g in self.generators]
        cd_scheduler = MultiStepLR(cd_optimizer, milestones=list(cfg.lr_milestones), gamma=cfg.lr_gamma)
        g_schedulers = [MultiStepLR(o, milestones=list(cfg.lr_milestones), gamma=cfg.lr_gamma) for o in g_optimizers]

        for e in range(cfg.epochs):
            print(f'\r{(e + 1) / cfg.epochs: .2%}', end='')
            if cfg.dynamic_weights and e % cfg.dyn_interval == 0 and e > 0:
                self.update_dynamic_weights(e)

            epoch_d_loss = epoch_g_loss = epoch_c_loss_real = epoch_c_loss_fake = 0.0
            batch_count = 0

            for target_label in self.samples.keys():
                labels = torch.full((cfg.batch_size,), target_label, dtype=torch.long, device=config.device)

                # --- Critic / classifier update (Algorithm 1, lines 4-13) ---
                for _ in range(cfg.cd_loopNo):
                    cd_optimizer.zero_grad()
                    real_samples = self.get_target_samples(target_label, cfg.batch_size)
                    z = torch.randn(cfg.batch_size, cfg.z_size, device=config.device)
                    fake_samples = self.generators[target_label](z).detach()

                    real_validity, real_logits = self.cd(real_samples)
                    fake_validity, _ = self.cd(fake_samples)
                    gp = self.gradient_penalty(real_samples, fake_samples)
                    d_loss_wgan = -torch.mean(real_validity) + torch.mean(fake_validity) + self.gp_gamma * gp
                    c_loss_real = self.classification_loss(real_logits, labels)

                    # Eq. 3 (minimised): L_D = lambda_adv * L_adv + lambda_cls * L_C
                    d_loss = self.lambda_adv * d_loss_wgan + self.lambda_cls * c_loss_real
                    d_loss.backward()
                    cd_optimizer.step()

                # --- Generator update (Algorithm 1, lines 14-21) ---
                for _ in range(cfg.g_loopNo):
                    g_optimizers[target_label].zero_grad()
                    z = torch.randn(cfg.batch_size, cfg.z_size, device=config.device)
                    gen_samples = self.generators[target_label](z)

                    fake_validity, fake_logits = self.cd(gen_samples)
                    g_loss_adv = -torch.mean(fake_validity)
                    c_loss_fake = self.classification_loss(fake_logits, labels)

                    with torch.no_grad():
                        real_features = self.cd.main_model(self.get_target_samples(target_label, cfg.batch_size))
                    fake_features = self.cd.main_model(gen_samples)
                    fm_loss = self.feature_matching_loss(fake_features, real_features)

                    g_loss = self.lambda_adv * g_loss_adv + self.lambda_cls * c_loss_fake + self.lambda_fm * fm_loss
                    g_loss.backward()
                    g_optimizers[target_label].step()

                epoch_d_loss += d_loss.item()
                epoch_g_loss += g_loss.item()
                epoch_c_loss_real += c_loss_real.item()
                epoch_c_loss_fake += c_loss_fake.item()
                batch_count += 1

            cd_scheduler.step()
            for s in g_schedulers:
                s.step()

            self.tracker.log_epoch(
                e + 1,
                epoch_d_loss / batch_count,
                epoch_g_loss / batch_count,
                epoch_c_loss_real / batch_count,
                epoch_c_loss_fake / batch_count,
            )

            if (e + 1) in [500, 1000, 1500, 2000]:
                self.visualize_gan_output(e + 1, config.path_config.dpl_tmg_gan_out)

        self.tracker.plot_metrics(config.path_config.dpl_tmg_gan_out)
        self.cd.eval()
        for g in self.generators:
            g.eval()
        save_dir = config.path_config.dpl_tmg_gan_out / "trained_models"
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.cd.state_dict(), save_dir / "cd_model.pth")
        for i, generator in enumerate(self.generators):
            torch.save(generator.state_dict(), save_dir / f"generator_{i}.pth")
        print(f"\nModels saved to {save_dir}")

    # ------------------------------------------------------------------ data
    def divideSamples(self, dataset: datasets.TrDataset) -> None:
        # Same result as v1 (class-wise tensors in original order), without O(n^2) concatenation.
        for k in torch.unique(dataset.labels).tolist():
            self.samples[k] = dataset.samples[dataset.labels == k]

    def get_target_samples(self, label: int, num: int) -> torch.Tensor:
        idx = torch.tensor(random.choices(range(len(self.samples[label])), k=num), device=self.samples[label].device)
        return self.samples[label][idx]

    # ------------------------------------------------------------ generation
    def postprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Gap 5. Round binary / one-hot columns to {0, 1}."""
        if config.GAN_config.round_binary_features:
            x = x.clone()
            x[:, self.binary_mask] = x[:, self.binary_mask].round()
        return x

    @torch.no_grad()
    def generate_samples(self, target_label: int, num: int):
        return self.postprocess(self.generators[target_label].generate_samples(num)).cpu()

    @torch.no_grad()
    def generate_qualified_samples(self, target_label: int, num: int, chunk: int = 4096):
        """Same accept rule as v1: keep a sample if C predicts target_label; after 10 rejections
        in a row for a slot, the next sample is accepted regardless. Done in batches for speed."""
        result = []
        produced = 0
        while produced < num:
            slots = min(chunk, num - produced)
            pending = torch.ones(slots, dtype=torch.bool, device=config.device)
            attempts = torch.zeros(slots, dtype=torch.long, device=config.device)
            out = torch.empty(slots, datasets.feature_num, device=config.device)
            while pending.any():
                idx = pending.nonzero(as_tuple=True)[0]
                cand = self.postprocess(self.generators[target_label].generate_samples(len(idx)))
                ok = (self.cd(cand)[1].argmax(1) == target_label) | (attempts[idx] >= 10)
                out[idx[ok]] = cand[ok]
                pending[idx[ok]] = False
                attempts[idx[~ok]] += 1
            result.append(out.cpu())
            produced += slots
            print(f'\r  Class {target_label}: generated {produced}/{num} ({produced / num:.1%})', end='', flush=True)
        print()
        return torch.cat(result)

    def visualize_gan_output(self, epoch, img_dir):
        with torch.no_grad():
            for g in self.generators:
                g.eval()
            for i in range(datasets.label_num):
                real = self.get_target_samples(i, 100).cpu().numpy()
                gen = self.generate_samples(i, 100).numpy()
                plot_class_tsne(real, gen, i, epoch, img_dir)
            for g in self.generators:
                g.train()


# Backward-compatible alias.
MYMETHOD = ReMWGANFM
