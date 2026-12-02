# ReMWGAN-FM v2 experiments: NSL-KDD and UNSW-NB15.
# For each dataset: train the GAN (2000 epochs), build the balanced set, then
# evaluate with the GPU DNN classifier (10 seeds, multi-class and binary).
# Run from the repository root.
$ErrorActionPreference = 'Continue'
$Host.UI.RawUI.WindowTitle = 'ReMWGAN-FM v2 experiments (do not close)'
$env:PYTHONWARNINGS = 'ignore'
$py = '.\venv\Scripts\python.exe'

$runs = @(
    @{ ds = 'NSL-KDD';   names = 'Normal,DoS,Probe,R2L,U2R' },
    @{ ds = 'UNSW-NB15'; names = 'Normal,DoS,Reconnaissance,Shellcode,Worms' }
)
foreach ($r in $runs) {
    $env:REMWGAN_DATASET = $r.ds
    $out = "$($r.ds)_ReMWGAN-FM-v2_results"
    Write-Host "`n=== [$($r.ds)] 1/3  Training ReMWGAN-FM v2 (2000 epochs) ===" -ForegroundColor Cyan
    & $py -u 'scripts\train_remwgan_fm.py'
    Write-Host "`n=== [$($r.ds)] 2/3  Multi-class classifier (10 seeds x 50 epochs) ===" -ForegroundColor Cyan
    & $py -u 'classification\classifier_torch.py' "$out\remwgan_fm_balanced.pkl" "$out\classification\multi_class" --mode multi --class-names $r.names
    Write-Host "`n=== [$($r.ds)] 3/3  Binary classifier (10 seeds x 50 epochs) ===" -ForegroundColor Cyan
    & $py -u 'classification\classifier_torch.py' "$out\remwgan_fm_balanced.pkl" "$out\classification\binary_class" --mode binary
}
Write-Host "`n=== ALL v2 EXPERIMENTS FINISHED ===" -ForegroundColor Green
