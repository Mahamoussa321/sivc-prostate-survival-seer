param(
    [ValidateSet("quick", "full")]
    [string]$Mode = "quick"
)

# We manually check Python exit codes, so warnings printed to stderr do not stop the runner.
$ErrorActionPreference = "Continue"

Write-Host "========================================"
Write-Host "SIVC survival reproducibility runner"
Write-Host "Mode: $Mode"
Write-Host "Project root: $(Get-Location)"
Write-Host "========================================"

New-Item -ItemType Directory -Force -Path ".\outputs" | Out-Null
New-Item -ItemType Directory -Force -Path ".\figures" | Out-Null
New-Item -ItemType Directory -Force -Path ".\tables" | Out-Null
New-Item -ItemType Directory -Force -Path ".\logs" | Out-Null

$seerScript = (Get-ChildItem ".\scripts\1_*seer*sivc*.py" | Where-Object { $_.Name -notlike "*backup*" } | Select-Object -First 1).FullName
$simScript  = (Get-ChildItem ".\scripts\2_*simulate*sivc*.py" | Select-Object -First 1).FullName
$figScript  = (Get-ChildItem ".\scripts\3_*make*sivc*figures*.py" | Select-Object -First 1).FullName
$calScript  = (Get-ChildItem ".\scripts\4_*calibration*.py" | Select-Object -First 1).FullName

$dataFile = ".\data\raw\seer_prostate\seer_prostate_case_listing_with_headers.csv"

if (!(Test-Path $dataFile)) {
    throw "Missing data file: $dataFile"
}
if (!(Test-Path $seerScript)) {
    throw "Missing SEER script."
}
if (!(Test-Path $simScript)) {
    throw "Missing simulation script."
}
if (!(Test-Path $figScript)) {
    throw "Missing figure script."
}
if (!(Test-Path $calScript)) {
    throw "Missing calibration script."
}

Write-Host "SEER script: $seerScript"
Write-Host "Simulation script: $simScript"
Write-Host "Figure script: $figScript"
Write-Host "Calibration script: $calScript"
Write-Host "Data file: $dataFile"

if ($Mode -eq "quick") {
    $maxPatients = 50000
    $seerRepeats = 1
    $seerEpochs = 20
    $seerPatience = 5

    $simNGrid = "1000,1500"
    $simRepeats = 2
    $simEpochs = 20
    $simPatience = 5

    $minSeerRepeats = 1
    $minSimRepeats = 1

    $tag = "QUICK_TEST"
}
else {
    $maxPatients = $null
    $seerRepeats = 20
    $seerEpochs = 50
    $seerPatience = 8

    $simNGrid = "1000,1500,2000,3000,4000"
    $simRepeats = 20
    $simEpochs = 100
    $simPatience = 12

    $minSeerRepeats = 2
    $minSimRepeats = 20

    $tag = "FULL_REPRODUCIBLE"
}

$primaryOut = ".\outputs\seer_primary_2010_2023_$tag"
$cleanOut   = ".\outputs\seer_clean_2010_2018_$tag"
$noTreatmentOut = ".\outputs\seer_clean_2010_2018_no_treatment_$tag"
$simOut     = ".\outputs\sivc_simulation_n_grid_$tag"
$figOut     = ".\figures\sivc_paper_figures_$tag"

function Run-PythonStep {
    param(
        [string]$StepName,
        [string[]]$ArgsList,
        [string]$LogFile
    )

    Write-Host ""
    Write-Host "========================================"
    Write-Host $StepName
    Write-Host "========================================"

    & python @ArgsList 2>&1 | Tee-Object $LogFile

    if ($LASTEXITCODE -ne 0) {
        throw "$StepName failed with exit code $LASTEXITCODE. See log: $LogFile"
    }
}

# -----------------------------
# 1. Primary SEER analysis
# -----------------------------
$primaryArgs = @(
    "-W", "ignore::SyntaxWarning",
    "-u", $seerScript,
    "--input", $dataFile,
    "--cohort", "primary",
    "--n-repeats", "$seerRepeats",
    "--epochs", "$seerEpochs",
    "--patience", "$seerPatience",
    "--models", "cox,linear,sivc",
    "--outdir", $primaryOut
)

if ($null -ne $maxPatients) {
    $primaryArgs += @("--max-patients", "$maxPatients")
}

Run-PythonStep `
    -StepName "Running primary SEER analysis" `
    -ArgsList $primaryArgs `
    -LogFile ".\logs\seer_primary_$tag.log"

# -----------------------------
# 2. Clean mature-follow-up sensitivity
# -----------------------------
$cleanArgs = @(
    "-W", "ignore::SyntaxWarning",
    "-u", $seerScript,
    "--input", $dataFile,
    "--cohort", "clean",
    "--n-repeats", "$seerRepeats",
    "--epochs", "$seerEpochs",
    "--patience", "$seerPatience",
    "--models", "cox,linear,sivc",
    "--outdir", $cleanOut
)

if ($null -ne $maxPatients) {
    $cleanArgs += @("--max-patients", "$maxPatients")
}

Run-PythonStep `
    -StepName "Running clean 2010-2018 sensitivity analysis" `
    -ArgsList $cleanArgs `
    -LogFile ".\logs\seer_clean_2010_2018_$tag.log"

# -----------------------------
# 3. Clean no-treatment sensitivity
# -----------------------------
$noTreatmentArgs = @(
    "-W", "ignore::SyntaxWarning",
    "-u", $seerScript,
    "--input", $dataFile,
    "--cohort", "clean",
    "--drop-treatment",
    "--n-repeats", "$seerRepeats",
    "--epochs", "$seerEpochs",
    "--patience", "$seerPatience",
    "--models", "cox,linear,sivc",
    "--outdir", $noTreatmentOut
)

if ($null -ne $maxPatients) {
    $noTreatmentArgs += @("--max-patients", "$maxPatients")
}

Run-PythonStep `
    -StepName "Running clean 2010-2018 no-treatment sensitivity analysis" `
    -ArgsList $noTreatmentArgs `
    -LogFile ".\logs\seer_clean_2010_2018_no_treatment_$tag.log"

# -----------------------------
# 3. Simulation study
# -----------------------------
$simArgs = @(
    "-W", "ignore::SyntaxWarning",
    "-u", $simScript,
    "--n-grid", $simNGrid,
    "--n-repeats", "$simRepeats",
    "--epochs", "$simEpochs",
    "--patience", "$simPatience",
    "--hidden", "32",
    "--dev-scale", "1.25",
    "--models", "cox,linear,sivc",
    "--outdir", $simOut
)

Run-PythonStep `
    -StepName "Running simulation study" `
    -ArgsList $simArgs `
    -LogFile ".\logs\simulation_$tag.log"

# -----------------------------
# 4. Figures and tables
# -----------------------------
$figArgs = @(
    "-W", "ignore::SyntaxWarning",
    "-u", $figScript,
    "--project-root", ".",
    "--seer-dir", $primaryOut,
    "--simulation-dir", $simOut,
    "--out-dir", $figOut,
    "--min-seer-repeats", "$minSeerRepeats",
    "--min-sim-repeats", "$minSimRepeats",
    "--dpi", "300"
)

Run-PythonStep `
    -StepName "Generating figures and tables" `
    -ArgsList $figArgs `
    -LogFile ".\logs\figures_$tag.log"

# -----------------------------
# 6. Calibration figures and tables
# -----------------------------
$calPrimaryArgs = @(
    "-W", "ignore::SyntaxWarning",
    "-u", $calScript,
    "--seer-dir", $primaryOut,
    "--out-dir", $figOut,
    "--prefix", "primary",
    "--dpi", "300"
)

Run-PythonStep `
    -StepName "Generating primary calibration plot and table" `
    -ArgsList $calPrimaryArgs `
    -LogFile ".\logs\calibration_primary_$tag.log"

$calCleanArgs = @(
    "-W", "ignore::SyntaxWarning",
    "-u", $calScript,
    "--seer-dir", $cleanOut,
    "--out-dir", $figOut,
    "--prefix", "clean_2010_2018",
    "--dpi", "300"
)

Run-PythonStep `
    -StepName "Generating clean 2010-2018 calibration plot and table" `
    -ArgsList $calCleanArgs `
    -LogFile ".\logs\calibration_clean_2010_2018_$tag.log"

Write-Host ""
Write-Host "========================================"
Write-Host "DONE"
Write-Host "Primary SEER output: $primaryOut"
Write-Host "Clean sensitivity output: $cleanOut"
Write-Host "Clean no-treatment output: $noTreatmentOut"
Write-Host "Simulation output: $simOut"
Write-Host "Figures/tables output: $figOut"
Write-Host "========================================"
