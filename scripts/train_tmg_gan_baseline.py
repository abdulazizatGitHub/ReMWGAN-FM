import context

import pickle

import torch

import training
from training import config, datasets, utils
from training.tmg_gan_reference import OriginalTMGGAN

if __name__ == '__main__':
    utils.set_random_state()

    original_tr_samples = datasets.tr_samples.clone()
    original_tr_labels = datasets.tr_labels.clone()

    print("\n--- Training Original TMG_GAN baseline ---")
    original_tmg_gan = OriginalTMGGAN()
    original_tmg_gan.fit(training.datasets.TrDataset())

    # --- Balance every class up to the largest class (same rule as ReMWGAN-FM) ---
    max_cnt = max([len(original_tmg_gan.samples[i]) for i in original_tmg_gan.samples.keys()])
    tr_samples_balanced = original_tr_samples.clone()
    tr_labels_balanced = original_tr_labels.clone()

    for i in original_tmg_gan.samples.keys():
        cnt_generated = max_cnt - len(original_tmg_gan.samples[i])
        if cnt_generated > 0:
            generated_samples = original_tmg_gan.generate_qualified_samples(i, cnt_generated)
            generated_labels = torch.full([cnt_generated], i)
            tr_samples_balanced = torch.cat([tr_samples_balanced, generated_samples])
            tr_labels_balanced = torch.cat([tr_labels_balanced, generated_labels])
            print(f"Generated {cnt_generated} samples for class {i}")

    out_path = config.path_config.run_dir / 'tmg_gan_balanced.pkl'
    with open(out_path, 'wb') as f:
        pickle.dump(
            (
                tr_samples_balanced.numpy(),
                tr_labels_balanced.numpy(),
                datasets.te_samples.numpy(),
                datasets.te_labels.numpy(),
            ),
            f,
        )
    print(f"TMG_GAN balanced dataset saved to {out_path}")
    torch.cuda.empty_cache()
