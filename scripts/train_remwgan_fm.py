import context

import json
import pickle

import torch

import training
from training import config, datasets, utils

if __name__ == '__main__':

    utils.set_random_state()

    # Save the exact configuration of this run for traceability.
    cfg = {k: v for k, v in vars(config.GAN_config).items()
           if not k.startswith('_') and isinstance(v, (int, float, str, bool, tuple, list))}
    cfg['dataset'] = config.path_config.dataset_name
    cfg['seed'] = config.seed
    with open(config.path_config.run_dir / 'run_config.json', 'w') as f:
        json.dump(cfg, f, indent=2)

    gan = training.ReMWGANFM()
    gan.fit(training.datasets.TrDataset())

    target_count = max([len(gan.samples[i]) for i in gan.samples.keys()])
    print(f"Target sample count for each class: {target_count}")
    for i in gan.samples.keys():
        current_count = len(gan.samples[i])
        cnt_generated = max(0, target_count - current_count)
        if cnt_generated > 0:
            generated_samples = gan.generate_qualified_samples(i, cnt_generated)
            generated_labels = torch.full([cnt_generated], i)
            datasets.tr_samples = torch.cat([datasets.tr_samples, generated_samples])
            datasets.tr_labels = torch.cat([datasets.tr_labels, generated_labels])
            print(f"Generated {cnt_generated} samples for class {i}")
        else:
            print(f"Class {i} already has {current_count} samples (>= target)")

    out_path = config.path_config.run_dir / 'remwgan_fm_balanced.pkl'
    with open(out_path, 'wb') as f:
        pickle.dump(
            (
                datasets.tr_samples.numpy(),
                datasets.tr_labels.numpy(),
                datasets.te_samples.numpy(),
                datasets.te_labels.numpy(),
            ),
            f,
        )
    print(f"Balanced dataset saved to {out_path}")
