$ErrorActionPreference = 'Stop'
$env:HF_HUB_OFFLINE = '1'
Set-Location -LiteralPath $PSScriptRoot
$python = '.\.venv\Scripts\python.exe'
& $python -B train_grounded_nq.py
if ($LASTEXITCODE -ne 0) { throw "Grounded training failed ($LASTEXITCODE)" }
& $python -B evaluate_nq.py --checkpoint data/nq/joint-grounded/weights.pt --output data/nq/joint-grounded/dev.json
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed ($LASTEXITCODE)" }
Write-Output 'Grounded training and evaluation completed.'

