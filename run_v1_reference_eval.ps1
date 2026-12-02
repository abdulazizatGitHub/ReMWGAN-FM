# Re-evaluates the ORIGINAL (v1) ReMWGAN-FM balanced UNSW-NB15 dataset (dpl_data.pkl)
# with the same GPU DNN classifier used for v2, so v1 and v2 are compared identically.
# Reads dpl_data.pkl only; run from the repository root.
$Host.UI.RawUI.WindowTitle = 'ReMWGAN-FM v1 reference evaluation - UNSW-NB15 (do not close)'
$env:PYTHONWARNINGS = 'ignore'
$py = '.\venv\Scripts\python.exe'
$pkl = 'dpl_data.pkl'
$out = 'v1_reference_eval\UNSW-NB15'
Write-Host '=== v1 UNSW-NB15: multi-class classifier (10 seeds x 50 epochs) ===' -ForegroundColor Cyan
& $py -u 'classification\classifier_torch.py' $pkl "$out\multi_class" --mode multi --class-names 'Normal,DoS,Reconnaissance,Shellcode,Worms'
Write-Host '=== v1 UNSW-NB15: binary classifier (10 seeds x 50 epochs) ===' -ForegroundColor Cyan
& $py -u 'classification\classifier_torch.py' $pkl "$out\binary_class" --mode binary
Write-Host "`n=== v1 REFERENCE EVALUATION FINISHED ===" -ForegroundColor Green
