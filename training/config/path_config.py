import os
from pathlib import Path

# Select the dataset with the REMWGAN_DATASET environment variable.
# Supported: 'UNSW-NB15' (default), 'NSL-KDD'.
dataset_name: str = os.environ.get('REMWGAN_DATASET', 'UNSW-NB15')

training: Path = Path(__file__).absolute().parent.parent
project: Path = training.parent

data: Path = project/'data'
datasets: Path = data/'datasets'

# v2: every dataset writes into its own results folder at the project root,
# e.g. NSL-KDD_ReMWGAN-FM-v2_results/ and UNSW-NB15_ReMWGAN-FM-v2_results/.
# Optional REMWGAN_RUN_TAG adds a suffix (used for ablation runs).
_tag = os.environ.get('REMWGAN_RUN_TAG', '').strip()
run_dir: Path = project/(f'{dataset_name}_ReMWGAN-FM-v2_{_tag}_results' if _tag
                         else f'{dataset_name}_ReMWGAN-FM-v2_results')
GAN_out: Path = run_dir/'GAN_output'
logs: Path = run_dir/'logs'
classifier: Path = run_dir/'classifier_output'

original_gan_out: Path = GAN_out/'ReMWGAN_FM'
dynamic_gan_out: Path = GAN_out/'ReMWGAN_FM_Dynamic'
dpl_tmg_gan_out: Path = GAN_out/'DPL_ReMWGAN_FM'
tmg_baseline_out: Path = GAN_out/'TMG_GAN_baseline'

# Create every output folder (the baseline models in this repo write to the other ones).
for i in (data, datasets, run_dir, GAN_out, logs, classifier,
          original_gan_out, dynamic_gan_out, dpl_tmg_gan_out, tmg_baseline_out):
    i.mkdir(parents=True, exist_ok=True)
