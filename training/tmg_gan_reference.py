import random
import torch
from torch.nn.functional import cross_entropy, cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from training import config, datasets, models
from scripts.visualize_gan_output import plot_gan_output_grid
from training.tracker import TrainingTracker

class OriginalTMGGAN:

    def __init__(self):
        self.generators = [
            models.GeneratorModel(config.GAN_config.z_size, datasets.feature_num).to(config.device)
            for _ in range (datasets.label_num)
        ]   

        self.cd = models.CDModel(datasets.feature_num, datasets.label_num).to(config.device)

        self.samples = dict()
        self.tracker = TrainingTracker("TMG_GAN_baseline_Training")

    def fit(self, dataset):

        self.cd.train()

        for i in self.generators:
            i.train()
        
        self.divideSamples(dataset)

        cd_optimizer = torch.optim.Adam(
                params=self.cd.parameters(),
                lr=config.GAN_config.cd_lr,
                betas=(0.5, 0.999),
            )
        
        g_optimizers = [
            torch.optim.Adam(
                params=self.generators[i].parameters(),
                lr=config.GAN_config.g_lr,
                betas=(0.5, 0.999),
            )
            for i in range(datasets.label_num)
        ]

        for e in range(config.GAN_config.epochs):
            print(f'\r{(e + 1) / config.GAN_config.epochs: .2%}', end='')

            epoch_d_loss = 0.0
            epoch_g_loss = 0.0
            epoch_c_loss = 0.0
            inter_cosine_vals = []
            intra_cosine_vals = []
            batch_count = 0

            for target_label in self.samples.keys():
                #train C and D
                for _ in range (config.GAN_config.cd_loopNo):
                    cd_optimizer.zero_grad()
                    real_samples = self.get_target_samples(target_label, config.GAN_config.batch_size)
                    score_real, predicted_labels = self.cd(real_samples)
                    score_real = score_real.mean()
                    generated_samples = self.generators[target_label].generate_samples(config.GAN_config.batch_size)
                    score_generated = self.cd(generated_samples)[0].mean()
                    d_loss = (score_generated - score_real) / 2
                    if predicted_labels.shape[1] == len(datasets.class_weights):
                        c_loss = cross_entropy(
                            input=predicted_labels,
                            target=torch.full([len(predicted_labels)], target_label, device=config.device),
                            weight=datasets.class_weights.to(config.device)
                        )
                    else:
                        c_loss = cross_entropy(
                            input=predicted_labels,
                            target=torch.full([len(predicted_labels)], target_label, device=config.device)
                        )
                    loss = d_loss + c_loss
                    loss.backward()
                    cd_optimizer.step()
                    epoch_d_loss += d_loss.item()
                    epoch_c_loss += c_loss.item()
                    batch_count += 1
                
                #train G
                for _ in range(config.GAN_config.g_loopNo):
                    g_optimizers[target_label].zero_grad()
                    generated_samples = self.generators[target_label].generate_samples(config.GAN_config.batch_size)
                    real_samples = self.get_target_samples(target_label, config.GAN_config.batch_size)
                    self.cd(real_samples)
                    hidden_real = self.cd.hidden_status
                    score_generated, predicted_labels = self.cd(generated_samples)
                    hidden_generated = self.cd.hidden_status
                    cd_hidden_loss = - cosine_similarity(hidden_real, hidden_generated).mean()
                    score_generated = score_generated.mean()
                    if predicted_labels.shape[1] == len(datasets.class_weights):
                        loss_label = cross_entropy(
                            input=predicted_labels,
                            target=torch.full([len(predicted_labels)], target_label, device=config.device),
                            weight=datasets.class_weights.to(config.device)
                        )
                    else:
                        loss_label = cross_entropy(
                            input=predicted_labels,
                            target=torch.full([len(predicted_labels)], target_label, device=config.device)
                        )

                    if e < 1000:
                        cd_hidden_loss = 0
                    
                    # --- Cosine Similarity Loss (Equations 2 & 3) ---
                    # Features for generated samples of class k
                    F_gen_k = self.cd.main_model(generated_samples)  # [B, D]
                    # Features for real samples of class k
                    F_real_k = self.cd.main_model(real_samples)      # [B, D]
                    # Ensure batch sizes are equal for intra-class calculation
                    assert F_gen_k.shape[0] == F_real_k.shape[0], "Batch sizes for generated and real samples must be equal for intra-class calculation."

                    # Normalize features
                    F_gen_k_norm = F_gen_k / F_gen_k.norm(dim=1, keepdim=True)
                    F_real_k_norm = F_real_k / F_real_k.norm(dim=1, keepdim=True)

                    # Intra-class similarity (Equation 2): pairwise (diagonal) between generated and real samples
                    intra_cos_values = (F_gen_k_norm * F_real_k_norm).sum(dim=1).abs()
                    intra_sim = intra_cos_values.mean()

                    # Inter-class similarity (Equation 3): mean over all other classes' generated samples
                    F_gen_j_list = []
                    for j in range(datasets.label_num):
                        if j == target_label:
                            continue
                        gen_j = self.generators[j].generate_samples(config.GAN_config.batch_size).to(config.device)
                        F_gen_j = self.cd.main_model(gen_j)
                        F_gen_j_list.append(F_gen_j)
                    F_gen_j_all = torch.cat(F_gen_j_list, dim=0)  # [(N-1)*B, D]
                    F_gen_j_norm = F_gen_j_all / F_gen_j_all.norm(dim=1, keepdim=True)

                    # Cosine similarity matrix: [B, (N-1)*B]
                    cos_matrix_inter = torch.mm(F_gen_k_norm, F_gen_j_norm.t()).abs()
                    # For each generated sample of class k, mean similarity to all other classes' generated samples
                    mean_sim_per_gen_k = cos_matrix_inter.mean(dim=1)
                    inter_sim = mean_sim_per_gen_k.mean() / (datasets.label_num - 1)  # Divide by (N-1) as per Equation 3

                    # Cosine loss (Equation 4)
                    cosine_loss = inter_sim - intra_sim

                    # --- Add to generator loss ---
                    g_loss = -score_generated + cd_hidden_loss + cosine_loss
                    g_loss.backward()
                    g_optimizers[target_label].step()
                    epoch_g_loss += g_loss.item()
            
            for i in g_optimizers:
                i.zero_grad()

            for i  in self.generators:
                i.generate_samples(3)
            
            g_hidden_losses = []

            for i, _ in enumerate(self.generators):
                for j, _ in enumerate(self.generators):
                    
                    if i == j:
                        continue
                    else:
                        g_hidden_losses.append(
                            cosine_similarity(
                                self.generators[i].hidden_status,
                                self.generators[j].hidden_status,
                            )
                        )
            
            g_hidden_losses = torch.stack(g_hidden_losses)
            inter_cosine = torch.mean(g_hidden_losses).item() if len(g_hidden_losses) > 0 else 0.0

            # Intra-class cosine similarity: pairwise between generated and real samples for each class
            intra_class_cosines = []
            with torch.no_grad():
                for k in range(datasets.label_num):
                    batch_size = min(len(self.samples[k]), 32)
                    gen_samples = self.generate_samples(k, batch_size).to(config.device)
                    real_samples = self.get_target_samples(k, batch_size).to(config.device)
                    F_gen = self.cd.main_model(gen_samples)
                    F_real = self.cd.main_model(real_samples)
                    # Normalize features
                    F_gen_norm = F_gen / F_gen.norm(dim=1, keepdim=True)
                    F_real_norm = F_real / F_real.norm(dim=1, keepdim=True)
                    # Pairwise cosine similarity (diagonal)
                    pairwise_cos = (F_gen_norm * F_real_norm).sum(dim=1).abs()
                    intra_class_cosines.append(pairwise_cos.mean().item())
            intra_cosine = float(np.mean(intra_class_cosines)) if len(intra_class_cosines) > 0 else 0.0
            g_hidden_losses.mean().backward()
            for i in g_optimizers:
                i.step()
            
            # Log and track metrics
            if batch_count > 0:
                # TrainingTracker expects (epoch, d_loss, g_loss, c_loss_real, c_loss_fake).
                # The baseline has a single classification loss (on real data).
                self.tracker.log_epoch(
                    e + 1,
                    epoch_d_loss / batch_count,
                    epoch_g_loss / batch_count,
                    epoch_c_loss / batch_count,
                    0.0,
                )
                self.tracker.logger.info(
                    f"Epoch {e + 1}: inter_cos={inter_cosine:.4f}, intra_cos={intra_cosine:.4f}"
                )
            
            if e + 1 in [500, 1000, 1500, 2000]:
                self.visualize_generated_samples(e + 1)
        
        print('')
        self.cd.eval()

        for i in self.generators:
            i.eval()
        
        # Plot metrics at the end
        self.tracker.plot_metrics(config.path_config.tmg_baseline_out)

        # --- Save trained models ---
        save_dir = config.path_config.tmg_baseline_out / "trained_models"
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save CD model
        torch.save(self.cd.state_dict(), save_dir / "cd_model.pth")

        # Save Generator models
        for i, generator in enumerate(self.generators):
            torch.save(generator.state_dict(), save_dir / f"generator_{i}.pth")

        print(f"\nModels saved to {save_dir}")


    def divideSamples(self, dataset: datasets.TrDataset) -> None:
        for sample, label in dataset:
            label = label.item()
            if label not in self.samples.keys():
                self.samples[label] = sample.unsqueeze(0)
            else:
                self.samples[label] = torch.cat([self.samples[label], sample.unsqueeze(0)])
    

    def get_target_samples(self, label: int, num: int) -> torch.Tensor:
        return torch.stack(
            random.choices(
                self.samples[label],
                k=num,
            )
        )
    

    def generate_samples(self, target_label: int, num: int):
        return self.generators[target_label].generate_samples(num).cpu().detach()
    

    def generate_qualified_samples(self, target_label: int, num: int):
        result = []
        patience = 10

        while len(result) < num:
            sample = self.generators[target_label].generate_samples(1)
            label = torch.argmax(self.cd(sample)[1])

            if label == target_label or patience == 0:
                result.append(sample.cpu().detach())
                patience = 10
            else:
                patience -= 1
        
        return torch.cat(result)

    def visualize_generated_samples(self, epoch):
        with torch.no_grad():
            real_samples = []
            generated_samples = []
            for i in range(datasets.label_num):
                real = self.get_target_samples(i, 100).cpu().numpy()
                gen = self.generate_samples(i, 100).cpu().numpy()
                real_samples.append(real)
                generated_samples.append(gen)
            plot_gan_output_grid(
                real_samples, generated_samples, epoch,
                config.path_config.tmg_baseline_out, n_classes=datasets.label_num, n_points=100
            )
            
            for i in self.generators:
                i.train()


# Backward-compatible alias for the original baseline implementation.
TMGGAN = OriginalTMGGAN
