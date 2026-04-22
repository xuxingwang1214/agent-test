param(
    [string]$Split = "train[:1]",
    [string]$Provider = "dashscope",
    [string]$Model = "qwen-plus-2025-07-28",
    [string]$ApiKey = "",
    [string]$BaseUrl = "",
    [double]$BetweenCallsSec = 2.0,
    [int]$MaxRetries = 10,
    [double]$Backoff429Sec = 8.0,
    [switch]$StrictApi,
    [switch]$NoViz
)

$ErrorActionPreference = "Stop"
$projectDir = Join-Path $HOME "Desktop\superclue_repro"
Set-Location $projectDir

if (-not [string]::IsNullOrWhiteSpace($ApiKey)) {
    $env:BENCH_API_KEY = $ApiKey
}

if (-not [string]::IsNullOrWhiteSpace($BaseUrl)) {
    $env:OPENAI_BASE_URL = $BaseUrl
}

if ([string]::IsNullOrWhiteSpace($env:BENCH_API_KEY) -and [string]::IsNullOrWhiteSpace($env:KIMI_API_KEY) -and [string]::IsNullOrWhiteSpace($env:MOONSHOT_API_KEY) -and [string]::IsNullOrWhiteSpace($env:DASHSCOPE_API_KEY) -and [string]::IsNullOrWhiteSpace($env:OPENAI_API_KEY)) {
    $secureKey = Read-Host "Enter API key (Kimi/DashScope/OpenAI compatible)" -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
    try {
        $env:BENCH_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
}

if ([string]::IsNullOrWhiteSpace($env:BENCH_API_KEY) -and [string]::IsNullOrWhiteSpace($env:KIMI_API_KEY) -and [string]::IsNullOrWhiteSpace($env:MOONSHOT_API_KEY) -and [string]::IsNullOrWhiteSpace($env:DASHSCOPE_API_KEY) -and [string]::IsNullOrWhiteSpace($env:OPENAI_API_KEY)) {
    throw "No API key found. Set -ApiKey or KIMI_API_KEY/MOONSHOT_API_KEY/DASHSCOPE_API_KEY/OPENAI_API_KEY."
}

$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:BENCH_MODE = "auto"
$env:API_PROVIDER = $Provider
$env:SUPERCLUE_SPLIT = $Split
$env:API_BETWEEN_CALLS_SEC = "$BetweenCallsSec"
$env:API_MAX_RETRIES = "$MaxRetries"
$env:API_429_BACKOFF_SEC = "$Backoff429Sec"
if ($StrictApi) { $env:API_ALLOW_PARTIAL = "false" } else { $env:API_ALLOW_PARTIAL = "true" }
if (-not [string]::IsNullOrWhiteSpace($Model)) {
    $env:BENCH_MODEL = $Model
}

Write-Host "[RUN] projectDir=$projectDir"
Write-Host "[RUN] split=$Split provider=$Provider mode=$env:BENCH_MODE strictApi=$StrictApi"

python smoke_superclue_pipeline.py
if ($LASTEXITCODE -ne 0) {
    throw "Benchmark run failed (smoke_superclue_pipeline.py exit code=$LASTEXITCODE)."
}

if (-not $NoViz) {
    python visualize_results.py
    if ($LASTEXITCODE -ne 0) {
        throw "Visualization failed (visualize_results.py exit code=$LASTEXITCODE)."
    }
}

Write-Host "[DONE] Summary: .\results\smoke_summary.json"
Get-Content .\results\smoke_summary.json

if (Test-Path .\results\benchmark_visualization.png) {
    Write-Host "[DONE] Figure: .\results\benchmark_visualization.png"
}
