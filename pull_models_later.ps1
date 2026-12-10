$ErrorActionPreference = "Stop"
$env:OLLAMA_MODELS = Join-Path $PSScriptRoot "llm"
$ollama = (Get-Command ollama -ErrorAction SilentlyContinue).Source
if (-not $ollama) { $ollama = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe" }
if (-not (Test-Path $ollama)) { throw "Please install Ollama first: https://ollama.com/download/windows" }
$models = @(
    'llama3.2-vision:11b',
    'llama3.2:3b',
    'llama3.1:8b',
    'mistral:7b-instruct-v0.3-q4_K_M',
    'qwen2.5:7b-instruct'
)
foreach ($model in $models) { & $ollama pull $model; if ($LASTEXITCODE -ne 0) { throw "Failed: $model" } }
& $ollama list
