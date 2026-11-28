# Starts KnowBot: builds the web UI once, then serves UI + API on http://127.0.0.1:8000
# Usage:  powershell -ExecutionPolicy Bypass -File .\start.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) { throw "Ollama is not installed: https://ollama.com/download" }
$models = (ollama list) -join "`n"
if ($models -notmatch "nomic-embed-text") { ollama pull nomic-embed-text }
if ($models -notmatch "qwen2.5:7b") { Write-Host "Tip: the Models page recommends a chat model for your GPU. Pulling qwen2.5:7b..."; ollama pull qwen2.5:7b }

if (-not (Test-Path ".venv\Scripts\python.exe")) { throw "Python venv missing. See README.md > Setup." }
if (-not (Test-Path "web\dist\index.html")) {
    npm --prefix web install
    npm --prefix web run build
}
Write-Host "KnowBot running at http://127.0.0.1:8000  (Ctrl+C to stop)"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
