param(
    [Parameter(Mandatory=$true)][string]$SshTarget,
    [string]$RemoteProject = '',
    [ValidateSet('bridge','gates')][string]$Source = 'bridge',
    [ValidateRange(1024,65535)][int]$Port = 8877,
    [switch]$CheckPackageOnly
)
$ErrorActionPreference = 'Stop'
if ($SshTarget -notmatch '^[A-Za-z0-9_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9_.-]*$') { throw 'Use user@host for SshTarget.' }
if (-not $RemoteProject) { $RemoteProject = '/home/' + $SshTarget.Split('@')[0] + '/aiparklog-2' }
if ($RemoteProject -notmatch '^/[A-Za-z0-9_./-]+$' -or $RemoteProject.Contains('..')) { throw 'RemoteProject must be a simple absolute Linux path.' }
$root = Split-Path $PSScriptRoot -Parent
$files = @('live_demo.py','live_support.py','ocr.py','course_demo/project_ocr.py','web/live.html','models/finetuned_xs.onnx','LICENSE.FastPlateOCR.txt','THIRD_PARTY_NOTICES.md')
foreach ($file in $files) { if (-not (Test-Path -LiteralPath (Join-Path $root $file))) { throw "Missing package file: $file" } }
$modelHash = (Get-FileHash -LiteralPath (Join-Path $root 'models/finetuned_xs.onnx') -Algorithm SHA256).Hash.ToLowerInvariant()
if ($modelHash -ne '4bd7e6c3424be3ee749023f65ddf76a80e8aabfdb4f1531290fb88c98f8f34c1') { throw 'Fine-tuned OCR hash mismatch.' }
if (-not $CheckPackageOnly) {
    Get-Command ssh.exe -ErrorAction Stop | Out-Null
    Get-Command scp.exe -ErrorAction Stop | Out-Null
}
$unique = [Guid]::NewGuid().ToString('N')
$temporary = Join-Path ([IO.Path]::GetTempPath()) ('aiparklog-live-' + $unique)
$remote = '/tmp/aiparklog-live-' + $unique
$python = $RemoteProject + '/.venv-cv/bin/python'
try {
    New-Item -ItemType Directory -Path $temporary -Force | Out-Null
    $archive = Join-Path $temporary 'bundle.zip'
    # Windows PowerShell 5.1 does not always load this dependency implicitly.
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $bundle = [IO.Compression.ZipFile]::Open($archive, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($file in $files) {
            # Явные '/' в ZIP нужны для распаковки архива Windows на Linux.
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($bundle, (Join-Path $root $file), $file.Replace('\','/'), [IO.Compression.CompressionLevel]::Optimal) | Out-Null
        }
    }
    finally { $bundle.Dispose() }
    if ($CheckPackageOnly) {
        # Exercise the same ZIP path as deployment, without SSH or camera access.
        $check = [IO.Compression.ZipFile]::OpenRead($archive)
        try {
            if ($check.Entries.Count -ne $files.Count) { throw 'Unexpected deployment ZIP entry count.' }
            foreach ($file in $files) {
                if (-not $check.GetEntry($file)) { throw "ZIP path missing: $file" }
            }
            $entry = $check.GetEntry('models/finetuned_xs.onnx').Open()
            $hasher = [Security.Cryptography.SHA256]::Create()
            try { $packedHash = [BitConverter]::ToString($hasher.ComputeHash($entry)).Replace('-','').ToLowerInvariant() }
            finally { $entry.Dispose(); $hasher.Dispose() }
            if ($packedHash -ne $modelHash) { throw 'Packed OCR model hash mismatch.' }
        }
        finally { $check.Dispose() }
        Write-Host 'LIVE_PACKAGE_OK: ZIP paths and fine-tuned model verified; no SSH connection made.'
        return
    }
    Write-Host 'Uploading isolated demo code and the verified fine-tuned model. Existing services stay running.'
    & ssh.exe $SshTarget "umask 077; mkdir $remote"
    if ($LASTEXITCODE -ne 0) { throw 'SSH directory preparation failed.' }
    & scp.exe $archive "${SshTarget}:$remote/bundle.zip"
    if ($LASTEXITCODE -ne 0) { throw 'SCP upload failed.' }
    & ssh.exe $SshTarget "test -x $python && $python -m zipfile -e $remote/bundle.zip $remote/app && $python $remote/app/live_demo.py --project $RemoteProject --check-models"
    if ($LASTEXITCODE -ne 0) { throw 'Model/environment check failed. See docs/LIVE_DEMO_RU.md.' }
    Write-Host "Open http://127.0.0.1:$Port in your browser after the server starts. Keep this window open."
    Write-Host 'Ctrl+C stops this demo. It does not stop the existing AIPARKLOG services.'
    # Одинаковый порт по обе стороны туннеля сохраняет проверку HTTP Host.
    & ssh.exe -tt -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L "127.0.0.1:${Port}:127.0.0.1:${Port}" $SshTarget "exec $python $remote/app/live_demo.py --project $RemoteProject --port $Port --source $Source"
    if ($LASTEXITCODE -notin @(0,130)) { throw 'Live demo or SSH tunnel ended with an error.' }
}
finally {
    if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary -Recurse -Force }
}
