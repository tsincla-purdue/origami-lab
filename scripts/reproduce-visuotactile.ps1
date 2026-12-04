[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Dataset,
    [Parameter(Mandatory = $true)][string]$Reference,
    [Parameter(Mandatory = $true)][string]$ReferenceBayes,
    [string]$HostDirectory,
    [string]$PrefixCache,
    [string]$Output = "runs/worldmodel/visuotactile-stage15",
    [string]$Python = $env:WORLDMODEL_PYTHON,
    [switch]$RegeneratedInputs,
    [switch]$VerifyReplay,
    [switch]$VerifyLivePlay
)

$ErrorActionPreference = "Stop"
if (-not $Python) { $Python = "python" }
$Npm = if ($env:OS -eq "Windows_NT") { "npm.cmd" } else { "npm" }
$SourceStatus = if ($RegeneratedInputs) { "regenerated" } else { "original" }

function Invoke-Checked {
    param([string]$Tool, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Arguments)
    & $Tool @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Tool exited with code $LASTEXITCODE" }
}

$Dataset = (Resolve-Path -LiteralPath $Dataset).Path
$Reference = (Resolve-Path -LiteralPath $Reference).Path
$ReferenceBayes = (Resolve-Path -LiteralPath $ReferenceBayes).Path
$HostArgs = @()
if ($HostDirectory) { $HostArgs = @("--host-dir", (Resolve-Path -LiteralPath $HostDirectory).Path) }
if ($PrefixCache) { $PrefixCache = (Resolve-Path -LiteralPath $PrefixCache).Path }
$Output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
New-Item -ItemType Directory -Path $Output | Out-Null

Push-Location (Join-Path $PSScriptRoot "..")
try {
    Invoke-Checked $Npm run worldmodel:build
    Invoke-Checked node scripts/retinal-acuity.mjs "$Output/optical-audit.json" "$Output/acuity-features"
    Invoke-Checked node scripts/replay-retinal-corpus.mjs --dataset $Dataset --output "$Output/pilot-retina" --per-split 2 @HostArgs
    $CacheArgs = if ($PrefixCache) { @("--prefix-cache", $PrefixCache) } else { @() }
    Invoke-Checked $Python -m worldmodel.train_visuotactile --dataset $Dataset --retina "$Output/pilot-retina" `
        --output "$Output/pilot-training" --benchmark @CacheArgs
    if (-not $PrefixCache) { $PrefixCache = "$Output/pilot-training/prefix-cache.pt" }
    Invoke-Checked node scripts/replay-retinal-corpus.mjs --dataset $Dataset --output "$Output/retina" @HostArgs
    if ($VerifyReplay) {
        Invoke-Checked node scripts/replay-retinal-corpus.mjs --dataset $Dataset --output "$Output/retina-repeat" @HostArgs
        $First = (Get-FileHash -Algorithm SHA256 "$Output/retina/retina.bin").Hash
        $Repeat = (Get-FileHash -Algorithm SHA256 "$Output/retina-repeat/retina.bin").Hash
        if ($First -ne $Repeat) { throw "Retinal replay fingerprints differ" }
    }
    Invoke-Checked $Python -m worldmodel.train_visuotactile --dataset $Dataset --retina "$Output/retina" `
        --prefix-cache $PrefixCache --output "$Output/model" --seed 17 --epochs 20
    $Model = "$Output/model/visuotactile-model.pt"
    $Bayes = "$Output/model/visuotactile-bayes.pt"
    $Diagnostic = "$Output/diagnostics"
    Invoke-Checked node scripts/spatial-diagnostic.mjs --output $Diagnostic --model $Reference --reference-bayes $ReferenceBayes `
        --visual-model $Model --visual-bayes $Bayes --python $Python
    Invoke-Checked $Python -m worldmodel.evaluate_visuotactile --model $Model --bayes $Bayes --reference $Reference `
        --reference-bayes $ReferenceBayes --forecast-input "$Diagnostic/forecast-input.json" --forecasts "$Diagnostic/forecasts.json" `
        --cases "$Diagnostic/cases.json" --output "$Diagnostic/evaluation.json"
    Invoke-Checked $Python -m worldmodel.evaluate_retinal_representation --model $Model --bayes $Bayes --reference $Reference `
        --reference-bayes $ReferenceBayes --dataset $Dataset --prefix-cache $PrefixCache --retina "$Output/retina" `
        --acuity "$Output/acuity-features" --output "$Output/representation.json"
    if ($VerifyLivePlay) {
        Invoke-Checked node scripts/play-worldmodel.mjs --visuotactile --model $Model --bayes $Bayes --python $Python `
            --output "$Output/play" --resume "$Output/play/lifetime.pt" --max-decisions 12 --candidates 12 --fresh-start
    }
    Invoke-Checked $Python -m unittest discover -s worldmodel -t .
    Invoke-Checked $Npm test
    Invoke-Checked $Python -m worldmodel.visuotactile_report --run $Output --source-status $SourceStatus
}
finally {
    Pop-Location
}
