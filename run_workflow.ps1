param(
    [string]$ProjectDir = $PSScriptRoot,
    [string]$Python = "python",
    [string]$DataDir = "",
    [int[]]$Folds = (1..10),
    [string[]]$Scenarios = @("early_to_late", "late_to_early"),
    [string]$Device = "cuda",
    [int]$TrainingWorkers = 0,
    [int]$GradientBatchSize = 4,
    [int]$ClusterJobs = 20,
    [switch]$RegionalOnly,
    [switch]$CompareClusters,
    [switch]$SkipTests,
    [switch]$SkipTraining,
    [switch]$SkipAttribution,
    [switch]$SkipClustering
)

$ErrorActionPreference = "Stop"
$ProjectDir = [System.IO.Path]::GetFullPath($ProjectDir)
if (-not $DataDir) { $DataDir = Join-Path $ProjectDir "sourceData" }
$FoldsFile = Join-Path $ProjectDir "folds.csv"
$ScalersDir = Join-Path $ProjectDir "scalers"
$RunsDir = Join-Path $ProjectDir "runs"
$AttributionsDir = Join-Path $ProjectDir "attributions"
$AttributionRoot = Join-Path $AttributionsDir "q95_sep15_gradientshap_lag180"
$EventsDir = Join-Path $ProjectDir "outputs\peak_attribution\events"
$Archive = Join-Path $ProjectDir "LSTM_gradientshap_lag180_all10folds.zip"
$ClusterOutput = Join-Path $ProjectDir "analysis\stage02_dtw_clustering\outputs_all10folds_k4"
$LogDir = Join-Path $ProjectDir "pipeline_logs"
if ($RegionalOnly) {
    $Archive = Join-Path $ProjectDir "LSTM_gradientshap_lag180_regional_all10folds.zip"
    $ClusterOutput = Join-Path $ProjectDir "analysis\stage02_dtw_clustering\outputs_regional_all10folds_k4"
}

function Assert-File([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Missing file: $Path"
    }
}

function Invoke-PythonStep {
    param(
        [Parameter(Mandatory=$true)][string]$Label,
        [Parameter(Mandatory=$true)][string[]]$PythonArgs
    )
    Write-Host "`n$Label" -ForegroundColor Cyan
    & $Python @PythonArgs
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed (exit code $LASTEXITCODE)"
    }
}

if ($Folds.Count -eq 0 -or ($Folds | Where-Object { $_ -lt 1 -or $_ -gt 10 })) {
    throw "-Folds values must be in 1..10"
}
if ($Scenarios.Count -eq 0 -or ($Scenarios | Where-Object { $_ -notin @("early_to_late", "late_to_early") })) {
    throw "-Scenarios accepts only early_to_late and late_to_early"
}

$null = Get-Command $Python -ErrorAction Stop
Assert-File (Join-Path $ProjectDir "workflow\run_lstm.py")
Assert-File (Join-Path $ProjectDir "workflow\standardize_lstm_data.py")
Assert-File (Join-Path $ProjectDir "workflow\attribute_flood_peaks.py")
Assert-File (Join-Path $ProjectDir "analysis\stage01_peak_attribution\build_allfold_pot_events.py")
Assert-File (Join-Path $ProjectDir "analysis\stage01_peak_attribution\pack_allfold_attributions.py")
Assert-File (Join-Path $ProjectDir "analysis\stage02_dtw_clustering\run_dtw_clustering.py")
Assert-File $FoldsFile
if (-not (Test-Path -LiteralPath $DataDir -PathType Container)) {
    throw "Missing data directory: $DataDir"
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$TranscriptPath = Join-Path $LogDir "stage01_peak_attribution_$Timestamp.log"
Start-Transcript -LiteralPath $TranscriptPath | Out-Null

try {
    Set-Location -LiteralPath $ProjectDir
    Write-Host "Project: $ProjectDir"
    Write-Host "Folds: $($Folds -join ', ')"
    Write-Host "Scenarios: $($Scenarios -join ', ')"
    Write-Host "Mode: $(if ($RegionalOnly) { 'Regional only' } else { 'Regional + Local' })"
    Write-Host "Rerun the same command after interruption; training and attribution use --resume."

    if (-not $SkipTests) {
        Invoke-PythonStep "Unit tests" @(
            "-m", "unittest", "-v",
            "tests.test_standardization",
            "tests.test_lstm_pipeline",
            "tests.test_flood_peak_attribution"
        )
    }

    foreach ($Scenario in $Scenarios) {
        Invoke-PythonStep "Scalers: $Scenario (10 folds)" @(
            "-m", "workflow.standardize_lstm_data",
            "--scenario", $Scenario,
            "--fold", "all",
            "--data-dir", $DataDir,
            "--folds-file", $FoldsFile,
            "--scalers-dir", $ScalersDir,
            "--sequence-length", "365"
        )
    }

    if (-not $SkipTraining) {
        foreach ($Scenario in $Scenarios) {
            foreach ($Fold in $Folds) {
                Invoke-PythonStep "Regional: $Scenario / Fold $Fold" @(
                    "-m", "workflow.run_lstm", "regional",
                    "--scenario", $Scenario,
                    "--fold", "$Fold",
                    "--fixed-epochs", "30",
                    "--device", $Device,
                    "--num-workers", "$TrainingWorkers",
                    "--data-dir", $DataDir,
                    "--folds-file", $FoldsFile,
                    "--scalers-dir", $ScalersDir,
                    "--runs-dir", $RunsDir,
                    "--resume"
                )
                if (-not $RegionalOnly) {
                    Invoke-PythonStep "Local: $Scenario / Fold $Fold" @(
                        "-m", "workflow.run_lstm", "local",
                        "--scenario", $Scenario,
                        "--fold", "$Fold",
                        "--fixed-epochs", "30",
                        "--device", $Device,
                        "--num-workers", "$TrainingWorkers",
                        "--data-dir", $DataDir,
                        "--folds-file", $FoldsFile,
                        "--scalers-dir", $ScalersDir,
                        "--runs-dir", $RunsDir,
                        "--resume"
                    )
                }
            }
        }
    }

    $EventArgs = @(
        (Join-Path $ProjectDir "analysis\stage01_peak_attribution\build_allfold_pot_events.py"),
        "--runs-dir", $RunsDir,
        "--scalers-dir", $ScalersDir,
        "--output-dir", $EventsDir,
        "--scenarios"
    ) + $Scenarios + @("--folds") + ($Folds | ForEach-Object { "$_" }) + @(
        "--percentile", "95",
        "--separation-days", "15"
    )
    if ($RegionalOnly) {
        $EventArgs += "--regional-only"
    }
    Invoke-PythonStep "Build observed-Q95 flood events (separation >= 15 days)" $EventArgs

    if (-not $SkipAttribution) {
        foreach ($Scenario in $Scenarios) {
            foreach ($Fold in $Folds) {
                $EventsFile = Join-Path $EventsDir "$Scenario\fold_$($Fold.ToString('00'))_events.csv"
                $Scopes = if ($RegionalOnly) { @("regional-unseen") } else { @("regional-unseen", "local") }
                foreach ($Scope in $Scopes) {
                    Invoke-PythonStep "Expected gradients: $Scenario / Fold $Fold / $Scope" @(
                        "-m", "workflow.attribute_flood_peaks",
                        "--scope", $Scope,
                        "--scenario", $Scenario,
                        "--events-file", $EventsFile,
                        "--fold", "$Fold",
                        "--sequence-length", "365",
                        "--explanation-length", "180",
                        "--background-size", "100",
                        "--gradient-samples", "64",
                        "--gradient-batch-size", "$GradientBatchSize",
                        "--device", $Device,
                        "--data-dir", $DataDir,
                        "--folds-file", $FoldsFile,
                        "--scalers-dir", $ScalersDir,
                        "--runs-dir", $RunsDir,
                        "--output-dir", $AttributionsDir,
                        "--resume"
                    )
                }
            }
        }
    }

    $PackArgs = @(
        (Join-Path $ProjectDir "analysis\stage01_peak_attribution\pack_allfold_attributions.py"),
        "--attribution-root", $AttributionRoot,
        "--output-zip", $Archive,
        "--scenarios"
    ) + $Scenarios + @("--folds") + ($Folds | ForEach-Object { "$_" })
    if ($RegionalOnly) {
        $PackArgs += @("--models", "regional")
    }
    Invoke-PythonStep "Validate and package all attributions" $PackArgs

    if (-not $SkipClustering) {
        $KMin = if ($CompareClusters) { "3" } else { "4" }
        $ClusterModels = if ($RegionalOnly) { "regional" } else { @("regional", "local") }
        $ClusterArgs = @(
            (Join-Path $ProjectDir "analysis\stage02_dtw_clustering\run_dtw_clustering.py"),
            "--archive", $Archive,
            "--output-dir", $ClusterOutput,
            "--models"
        ) + $ClusterModels + @(
            "--basin-list", (Join-Path $ProjectDir "data\config\analysis_basins_370.csv"),
            "--k-min", $KMin,
            "--k-max", "4",
            "--max-iter", "20",
            "--max-iter-barycenter", "15",
            "--n-init", "3",
            "--silhouette-sample-size", "1000",
            "--random-seed", "20260919",
            "--n-jobs", "$ClusterJobs",
            "--parallel-fits", "1",
            "--resume"
        )
        Invoke-PythonStep "DTW clustering (k=$KMin..4)" $ClusterArgs
        if ($CompareClusters) {
            Invoke-PythonStep "Regional DTW fit and merge comparison" @(
                (Join-Path $ProjectDir "analysis\stage02_dtw_clustering\compare_partitions.py"),
                $ClusterOutput, "--jobs", "$ClusterJobs"
            )
        }
    }

    Write-Host "`nPipeline complete." -ForegroundColor Green
    Write-Host "Events: $EventsDir"
    Write-Host "Attribution archive: $Archive"
    Write-Host "Clustering: $ClusterOutput"
    Write-Host "Log: $TranscriptPath"
}
finally {
    Stop-Transcript -ErrorAction SilentlyContinue | Out-Null
}
