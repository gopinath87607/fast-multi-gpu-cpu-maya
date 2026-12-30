# Tuned Windows 16 GB+ GPU (e.g. ROG Flow XG Mobile RTX 3080 16 GB) RPC part-server launcher
# for DeepSeek-V4.1-Flash UD-Q2_K_XL (--part-from 39: Layer 39 384/384 100% host-free in VRAM
# + 100/128 DSpark experts in VRAM + LM head + lossless decode fusions/TC/Q8-Markov).
#
# Pre-sliced 25.8 GB weights on HuggingFace (works for --part-from 39, 38, or 37):
#   hf download gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37 --local-dir C:\maya-part37
#
# Pairs with Linux front config: configs/ds4/maya-ds4-1214-ud-q2-k-xl-1m-rpc39.json
# and Linux launch script:       tools/ds4/restart-ds4-1214-q2kxl-1m-rpc-clean.sh <WIN_IP>:50052
#
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
param(
    [string]$Exe = "C:\fast-multi-gpu-cpu-maya\build\Release\maya-ds4.exe",
    [string]$PackDir = "C:\maya-part37\maya-ds4",
    [string]$Profile = "",
    [int]$Port = 50052,
    [int]$PartFrom = 39,
    [int]$Gpu = 0,
    [int]$ReserveMiB = 600,
    [int]$MaxContext = 1048576,
    [int]$DraftVram = 100,
    [int]$CpuThreads = 8
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $Exe)) {
    throw "maya-ds4.exe not found at $Exe — build Release first (see docs/DS4-RPC-GUIDE.md)."
}
if (-not (Test-Path $PackDir)) {
    throw @"
Compact RPC pack directory not found at $PackDir.
Download the pre-sliced 25.8 GB pack from HuggingFace:
  pip install -U huggingface_hub
  hf download gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37 --local-dir C:\maya-part37
Or slice locally from your Linux full pack with tools/ds4/build_part_slice.py (see docs/DS4-RPC-GUIDE.md).
"@
}

$ParentDir = Split-Path -Parent (Resolve-Path $PackDir)
if ([string]::IsNullOrWhiteSpace($Profile)) {
    $Profile = Join-Path $ParentDir "expert-profile.bin"
}

# Keep ds4.txt's model_dir synced with the actual folder containing part37.bin/dummy.bin so
# downloading the HuggingFace repo into any directory (e.g. D:\maya-part37) works seamlessly.
$Ds4Txt = Join-Path $PackDir "ds4.txt"
if ((Test-Path $Ds4Txt) -and ((Test-Path (Join-Path $ParentDir "part37.bin")) -or (Test-Path (Join-Path $ParentDir "part$PartFrom.bin")))) {
    $ModelDirUnix = ($ParentDir -replace '\\', '/')
    $Lines = Get-Content $Ds4Txt
    $Expected = "model_dir $ModelDirUnix"
    if (-not ($Lines -contains $Expected)) {
        Write-Host "Updating model_dir in $Ds4Txt -> $ModelDirUnix"
        $Updated = $Lines | ForEach-Object {
            if ($_ -like "model_dir *") { $Expected } else { $_ }
        }
        [System.IO.File]::WriteAllLines($Ds4Txt, $Updated, (New-Object System.Text.UTF8Encoding($false)))
    }
}

# Verified lossless decode / TensorCore / fusion / Q8-Markov flags for the 16 GB+ part server.
# With --part-from 39 and DS4_DRAFT_VRAM=100 on RTX 3080 16 GB:
#   - Layer 39 fits 384/384 experts in VRAM (5.20 GB, 100% host-free)
#   - DSpark blocks 0..2 fit 100/128 hottest experts each in VRAM (5.64 GB, ~98% hit rate)
#   - Only 84 cold DSpark experts (~1.58 GB total) stay in Windows RAM (--mmap-experts off)
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:DS4_DRAFT_VRAM = "$DraftVram"
$env:DS4_DSPARK_CONF = "0.60"
$env:DS4_MARKOV_Q8 = "1"
$env:DS4_MARKOV_MARGIN = "12.0"
$env:DS4_RECENT = "32"
$env:DS4_RECENT_FIT = "2"
$env:DS4_HC_STREAM = "0"
$env:MAYA_DS4_ATTN_OL = "1"
$env:DS4_HC_FUSE = "2"
$env:DS4_HC_MSN = "1"
$env:DS4_HC_MIX_SPLIT = "1"
$env:DS4_ROUTE_FUSE = "2"
$env:DS4_ROUTE_WARP = "1"
$env:DS4_PUB_FOLD = "1"
$env:DS4_Q8MV_TC = "2"
$env:DS4_BF16_TC = "1"
$env:DS4_INDEX_TC = "1"
$env:DS4_DECODE_TRIM = "15"
$env:DS4_FIN_FOLD = "1"
$env:DS4_KV_ONE = "1"
$env:DS4_X_EARLY = "1"
$env:DS4_LATE_POST = "1"
$env:DS4_SMCOPY_IN = "1"
# Keep profiling off for max throughput (set DS4_POOL_PROF=1 only for diagnostics)
Remove-Item Env:DS4_POOL_PROF -ErrorAction SilentlyContinue

$argsList = @(
    "--pack", $PackDir,
    "--gpus", "$Gpu",
    "--max-context", "$MaxContext",
    "--reserve-mib", "$ReserveMiB",
    "--cpu-threads", "$CpuThreads",
    "--mmap-experts", "off",
    "--dspark-conf", "0.60",
    "--part-serve", "$Port",
    "--part-from", "$PartFrom",
    "--verbose"
)

if (Test-Path $Profile) {
    $argsList += @("--expert-profile", $Profile, "--profile-readonly")
}

Write-Host "Starting maya-ds4 RPC part server on TCP :$Port (--part-from $PartFrom, DS4_DRAFT_VRAM=$DraftVram, GPU $Gpu) ..."
& $Exe @argsList
