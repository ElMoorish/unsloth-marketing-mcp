<#
.SYNOPSIS
  Adds the Unsloth Studio Marketing connector to Claude Desktop without the .mcpb extension.
  Use this when the extension will not install (for example on Microsoft Store builds of Claude Desktop).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\install-claude-desktop.ps1 -Workspace "$HOME\UnslothMarketing"
#>
param(
  [string]$Workspace = "$HOME\UnslothMarketing",
  [string]$StudioUrl = "http://127.0.0.1:8888"
)
$ErrorActionPreference = "Stop"

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) {
  Write-Host "uv was not found. Install it first: powershell -c `"irm https://astral.sh/uv/install.ps1 | iex`"" -ForegroundColor Yellow
  exit 1
}

$secure = Read-Host "Unsloth Studio API key (full access, from Studio Settings > API)" -AsSecureString
$key = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure))
if (-not $key.StartsWith("sk-unsloth-")) { Write-Host "That does not look like an Unsloth key (sk-unsloth-...)." -ForegroundColor Yellow }

New-Item -ItemType Directory -Force -Path $Workspace | Out-Null

# Standard installer path, plus the Microsoft Store (MSIX) path, which virtualises %APPDATA%.
$targets = @("$env:APPDATA\Claude\claude_desktop_config.json")
Get-ChildItem "$env:LOCALAPPDATA\Packages" -Directory -Filter "Claude_*" -ErrorAction SilentlyContinue | ForEach-Object {
  $targets += Join-Path $_.FullName "LocalCache\Roaming\Claude\claude_desktop_config.json"
}

$entry = [ordered]@{
  command = $uv
  args    = @("run", "--directory", $repo, "src\server.py")
  env     = [ordered]@{
    UNSLOTH_STUDIO_URL  = $StudioUrl
    UNSLOTH_API_KEY     = $key
    MARKETING_WORKSPACE = (Resolve-Path $Workspace).Path
  }
}

foreach ($cfg in $targets) {
  $dir = Split-Path $cfg
  if (-not (Test-Path $dir)) { continue }
  $json = if (Test-Path $cfg) { Get-Content $cfg -Raw | ConvertFrom-Json } else { [pscustomobject]@{} }
  if (-not $json.PSObject.Properties["mcpServers"]) { $json | Add-Member mcpServers ([pscustomobject]@{}) }
  if (Test-Path $cfg) { Copy-Item $cfg "$cfg.bak" -Force }
  $json.mcpServers | Add-Member -Force "unsloth-marketing-studio" ([pscustomobject]$entry)
  $json | ConvertTo-Json -Depth 10 | Set-Content -Encoding UTF8 $cfg
  Write-Host "Updated $cfg (backup at $cfg.bak)" -ForegroundColor Green
}

Write-Host "Pre-installing dependencies..."
& $uv sync --directory $repo --no-dev | Out-Null
Write-Host "Done. Quit Claude Desktop from the system tray icon (closing the window is not enough) and start it again."
