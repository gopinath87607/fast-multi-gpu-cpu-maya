# Tuned Windows 16 GB+ GPU (e.g. ROG Flow XG Mobile RTX 3080 16 GB) RPC part-server launcher
# for DeepSeek-V4.1-Flash (auto-detects GGUF UD-Q2_K_XL vs EXL3 2.9bpw from ds4.txt!).
#   - --part-from 39 (15.1 GB): Layer 39 (384/384 host-free in VRAM) + 100-112/128 DSpark in VRAM
#   - --part-from 37 (UD-Q2_K_XL, 25.8 GB, 32.35 @ 8.1K / 30.95 reason / 29.93 @ 32.3K / 28.36 avg5 ATH on 32 GB Windows):
#       -PackDir C:\maya-part32\maya-ds4 -Port 50052 -PartFrom 37 -ReserveMiB 750 -DraftVram 96 -CopyGb 12 -CpuThreads 8 -DnPair 2
#       (11.3 GB VRAM + 100% of spilled experts pinned in Windows RAM via DMA, 0 cold SSD experts)
#   - --part-from 37 (EXL3 2.9bpw, 24.8 GB, 26.16 @ 8.1K / 26.05 warm / 24.46 reason / 23.67 @ 32.3K / 23.84 avg5 record!):
#       -PackDir C:\maya-part37-29bpw\maya-ds4 -Port 50052 -PartFrom 37 -ReserveMiB 750 -DraftVram 96 -CpuThreads 8
#       (10.65 GB VRAM + 784 MiB free above WDDM floor + 100% RAM-backed spill, -22.5 GiB Linux RAM!)
#   - --part-from 36 (UD-Q2_K_XL, 31.1 GB, 26.50 tok/s 5-test avg on 32 GB Windows):
#       -PartFrom 36 -DraftVram 64 -CopyGb 12 -CpuThreads 8
#       (11.2 GB VRAM + 12.0 GB WDDM-pinned RAM DMA, 0.0 GB unbuffered SSD reads, 9.45 GiB free Win RAM)
#
# Pre-sliced ~25 GB weights on HuggingFace (each supports --part-from 39, 38, or 37):
#   UD-Q2_K_XL (GGUF): hf download gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37 --local-dir C:\maya-part37
#   EXL3 2.9bpw:       hf download gopi87/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw-RPC-Part37 --local-dir C:\maya-part37-29bpw
#
# Pairs with Linux front launchers:
#   UD-Q2_K_XL (part39):  tools/ds4/restart-ds4-1214-q2kxl-1m-rpc-clean.sh <WIN_IP>:50052
#   UD-Q2_K_XL (part37):  tools/ds4/start-ds4-1214-q2kxl-1m-rpc37.sh <WIN_IP>:50052
#   UD-Q2_K_XL (part36):  tools/ds4/start-ds4-1214-q2kxl-1m-rpc36.sh <WIN_IP>:50052
#   EXL3 2.9bpw (part37): tools/ds4/start-ds4-1214-2.9bpw-1m-rpc37.sh <WIN_IP>:50052
#   EXL3 2.9bpw (part39): tools/ds4/restart-ds4-1214-2.9bpw-1m-rpc-clean.sh <WIN_IP>:50052
#
# Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
param(
    [string]$Exe = "C:\fast-multi-gpu-cpu-maya\build\Release\maya-ds4.exe",
    [string]$PackDir = "C:\maya-part37\maya-ds4",
    [string]$Profile = "",
    [int]$Port = 50052,
    [int]$PartFrom = 39,
    [int]$Gpu = 0,
    [int]$ReserveMiB = 750,
    [int]$MaxContext = 1048576,
    [int]$DraftVram = 100,
    [int]$DraftRecent = -1,
    [int]$DraftShortlist = 0,
    [string]$DraftDenseQ8 = "1",
    [int]$RoutePred = 1,
    [int]$PrefillCpu = 1,
    [int]$CpuThreads = 8,
    [ValidateSet("", "cores", "pcores", "node", "smt")]
    [string]$CpuLane = "",
    [int]$PrefillChunk = 8384,
    [double]$DraftPrior = 0.05,
    [int]$DnPair = 2,
    [int]$DsparkSample = 0,
    [double]$RouteBias = 0.0,
    [string]$RouteBiasRows = "",
    [double]$OffVramSkip = 0.0,
    [double]$OffVramSkipRows = 0.0,
    [int]$DecodeTrim = -1,
    [ValidateSet("off", "on", "auto")]
    [string]$MmapExperts = "off",
    [double]$CopyGb = 0,
    [switch]$FullDraft
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $Exe)) {
    throw "maya-ds4.exe not found at $Exe — build Release first (see docs/DS4-RPC-GUIDE.md)."
}
if (-not (Test-Path $PackDir)) {
    throw @"
Compact RPC pack directory not found at $PackDir.
Download a pre-sliced ~25 GB pack from HuggingFace:
  pip install -U huggingface_hub
  # UD-Q2_K_XL (GGUF, 25.8 GB):
  hf download gopi87/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-RPC-Part37 --local-dir C:\maya-part37
  # EXL3 2.9bpw (24.8 GB):
  hf download gopi87/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw-RPC-Part37 --local-dir C:\maya-part37-29bpw
Or slice locally from your Linux full pack with tools/ds4/build_part_slice.py (see docs/DS4-RPC-GUIDE.md).
"@
}

$ParentDir = Split-Path -Parent (Resolve-Path $PackDir)
if ([string]::IsNullOrWhiteSpace($Profile)) {
    $Profile = Join-Path $ParentDir "expert-profile.bin"
}

$Ds4Txt = Join-Path $PackDir "ds4.txt"
$IsGguf = $false
if (Test-Path $Ds4Txt) {
    $Lines = Get-Content $Ds4Txt
    $IsGguf = ($Lines -contains "format gguf")
    # Keep ds4.txt's model_dir synced with the actual folder containing part37.bin/dummy.bin so
    # downloading either HuggingFace repo into any directory (e.g. D:\maya-part37-29bpw) works seamlessly.
    if ((Test-Path (Join-Path $ParentDir "part37.bin")) -or (Test-Path (Join-Path $ParentDir "part32.bin")) -or (Test-Path (Join-Path $ParentDir "part$PartFrom.bin"))) {
        $ModelDirUnix = ($ParentDir -replace '\\', '/')
        $Expected = "model_dir $ModelDirUnix"
        if (-not ($Lines -contains $Expected)) {
            Write-Host "Updating model_dir in $Ds4Txt -> $ModelDirUnix"
            $Updated = $Lines | ForEach-Object {
                if ($_ -like "model_dir *") { $Expected } else { $_ }
            }
            [System.IO.File]::WriteAllLines($Ds4Txt, $Updated, (New-Object System.Text.UTF8Encoding($false)))
        }
    }
}

# GGUF packs support DS4_DECODE_TRIM=15; EXL3 packs use DS4_DECODE_TRIM=12 (bits 1-2 are GGUF-only).
if ($DecodeTrim -lt 0) {
    $DecodeTrim = if ($IsGguf) { 15 } else { 12 }
}

# Verified lossless decode / TensorCore / fusion / Q8-Markov flags for the 16 GB+ part server.
# With --part-from 39 and DS4_DRAFT_VRAM=100 on RTX 3080 16 GB:
#   - Layer 39 fits 384/384 experts in VRAM (5.0-5.2 GB, 100% host-free)
#   - DSpark blocks 0..2 fit 100/128 hottest experts each in VRAM (5.64 GB, ~98% hit rate)
#   - Only 84 cold DSpark experts (~1.58 GB total) stay in Windows RAM (--mmap-experts off)
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:DS4_DRAFT_VRAM = "$DraftVram"
if ($DraftRecent -lt 0) {
    $DraftRecent = if ($DraftVram -gt 16 -and $DraftVram -lt 128) { 16 } else { 0 }
}
if ($DraftRecent -gt 0) {
    $env:DS4_DRAFT_RECENT = "$DraftRecent"
} else {
    Remove-Item Env:DS4_DRAFT_RECENT -ErrorAction SilentlyContinue
}
# Leave DraftShortlist=0 (full vocab, default) on DeepSeek: its 129K tokenizer places code tokens above 49152.
if ($DraftShortlist -ge 1024) {
    $env:DS4_DRAFT_SHORTLIST = "$DraftShortlist"
} else {
    Remove-Item Env:DS4_DRAFT_SHORTLIST -ErrorAction SilentlyContinue
}
$env:DS4_DRAFT_PRIOR = "$DraftPrior"
if ($DnPair -gt 0) {
    $env:MAYA_IQ_DN_PAIR = "$DnPair"
} else {
    Remove-Item Env:MAYA_IQ_DN_PAIR -ErrorAction SilentlyContinue
}
if ($DsparkSample -gt 0) {
    $env:DS4_DSPARK_SAMPLE = "1"
} else {
    Remove-Item Env:DS4_DSPARK_SAMPLE -ErrorAction SilentlyContinue
}
if ($RouteBias -gt 0) {
    $env:DS4_ROUTE_BIAS = "$RouteBias"
} else {
    Remove-Item Env:DS4_ROUTE_BIAS -ErrorAction SilentlyContinue
}
if (-not [string]::IsNullOrWhiteSpace($RouteBiasRows)) {
    $env:DS4_ROUTE_BIAS_ROWS = "$RouteBiasRows"
} else {
    Remove-Item Env:DS4_ROUTE_BIAS_ROWS -ErrorAction SilentlyContinue
}
if ($OffVramSkip -gt 0) {
    $env:DS4_OFFVRAM_SKIP_W = "$OffVramSkip"
} else {
    Remove-Item Env:DS4_OFFVRAM_SKIP_W -ErrorAction SilentlyContinue
}
if ($OffVramSkipRows -gt 0) {
    $env:DS4_OFFVRAM_SKIP_ROWS = "$OffVramSkipRows"
} else {
    Remove-Item Env:DS4_OFFVRAM_SKIP_ROWS -ErrorAction SilentlyContinue
}
$env:DS4_DSPARK_CONF = "0.60"
$env:DS4_MARKOV_Q8 = "1"
$env:DS4_MARKOV_MARGIN = "12.0"
if (-not [string]::IsNullOrWhiteSpace($DraftDenseQ8) -and $DraftDenseQ8 -ne "0" -and $DraftDenseQ8 -ne "off") {
    $env:DS4_DRAFT_DENSE_Q8 = "$DraftDenseQ8"
} else {
    Remove-Item Env:DS4_DRAFT_DENSE_Q8 -ErrorAction SilentlyContinue
}
if ($PrefillCpu -gt 0) {
    $env:MAYA_DS4_PREFILL_CPU = "1"
    $env:DS4_PREFILL_CPU_SORT = "1"
    $env:DS4_PREFILL_CPU_CHEAP = "1"
    $env:DS4_PREFILL_CPU_MAX_T = "$PrefillChunk"
} else {
    Remove-Item Env:MAYA_DS4_PREFILL_CPU -ErrorAction SilentlyContinue
}
$env:DS4_RECENT = "32"
$env:DS4_RECENT_FIT = "2"
$env:DS4_RECENT_SCORE = "1"
if ($RoutePred -gt 0) {
    $env:DS4_ROUTE_PRED = "$RoutePred"
} else {
    Remove-Item Env:DS4_ROUTE_PRED -ErrorAction SilentlyContinue
}
$env:DS4_FLOW_COPY_DMA = "1"
if (-not [string]::IsNullOrWhiteSpace($CpuLane)) {
    $env:MAYA_DS4_CPU_LANE = "$CpuLane"
} else {
    Remove-Item Env:MAYA_DS4_CPU_LANE -ErrorAction SilentlyContinue
}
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
$env:DS4_DECODE_TRIM = "$DecodeTrim"
$env:DS4_FIN_FOLD = "1"
$env:DS4_KV_ONE = "1"
$env:DS4_X_EARLY = "1"
$env:DS4_LATE_POST = "1"
$env:DS4_SMCOPY_IN = "1"
if (-not $IsGguf) {
    # Verified lossless EXL3 GPU/CPU speedups (zero effect on GGUF packs)
    $env:MAYA_EXL3_MV12_OPT = "1"
    $env:MAYA_EXL3_AVX2_SHUF = "1"
    $env:DS4_CPU_W16 = "1"
    $env:DS4_X3_FAT_ROWS = "64"
    $env:DS4_STREAM_COALESCE = "1"
    $env:DS4_EXL3_DIRECT_SWAPS = "1"
    $env:DS4_EXL3_DIRECT_SWAPS_PP = "1"
    $env:DS4_ATTN_SLAB_MB = "16"
    $env:DS4_W16_MB = "32"
}
# Keep profiling off for max throughput (set DS4_POOL_PROF=1 only for diagnostics)
Remove-Item Env:DS4_POOL_PROF -ErrorAction SilentlyContinue
if ($CopyGb -gt 0) {
    $env:DS4_COPY_GB = "$CopyGb"
} else {
    Remove-Item Env:DS4_COPY_GB -ErrorAction SilentlyContinue
}
if ($FullDraft) {
    $env:MAYA_POOL_FULL_DRAFT = "1"
} else {
    Remove-Item Env:MAYA_POOL_FULL_DRAFT -ErrorAction SilentlyContinue
}
# Protocol v2: bit-exact wire trim + idle recent-slot settling on by default; BF16 allowed if client requests it.
$env:DS4_POOL_TRIM = "1"
$env:DS4_POOL_IDLE_SETTLE = "1"

$argsList = @(
    "--pack", $PackDir,
    "--gpus", "$Gpu",
    "--max-context", "$MaxContext",
    "--reserve-mib", "$ReserveMiB",
    "--prefill-chunk", "$PrefillChunk",
    "--vision", "off",
    "--mmap-experts", "$MmapExperts",
    "--threads", "on",
    "--dspark-conf", "0.60",
    "--part-serve", "$Port",
    "--part-from", "$PartFrom",
    "--verbose"
)
if ($CpuThreads -gt 0) {
    $argsList += @("--cpu-threads", "$CpuThreads")
}

if (Test-Path $Profile) {
    $argsList += @("--expert-profile", $Profile, "--profile-readonly")
}

$FmtLabel = if ($IsGguf) { "GGUF" } else { "EXL3" }
Write-Host "Starting maya-ds4 RPC part server ($FmtLabel, DECODE_TRIM=$DecodeTrim, mmap=$MmapExperts) on TCP :$Port (--part-from $PartFrom, DS4_DRAFT_VRAM=$DraftVram, GPU $Gpu) ..."
& $Exe @argsList
