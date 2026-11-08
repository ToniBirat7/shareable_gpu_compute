# Install dscp on Windows, as this user, with no administrator:
#
#   irm https://github.com/ToniBirat7/dscp/releases/latest/download/install.ps1 | iex
#
# What install.sh is on Linux and macOS (D40): the release's signed list is
# checked against the key this script carries, the binary against the list, and
# the binary is run once before it is put in place.
#
#   DSCP_VERSION        a release (v0.12.10) instead of the latest
#   DSCP_DIST           a folder holding a release, instead of GitHub
#   DSCP_BIN            where to install (default %LOCALAPPDATA%\Programs\dscp)
#   DSCP_INSECURE=1     go on when the signature cannot be checked (never when it is wrong)
#
# The key is filled in by scripts/ops/release.sh from worker/release-key.hex
# when it writes dist/; this copy in the repository carries none. Windows'
# PowerShell and .NET have no Ed25519, so it is checked here, RFC 8032 section
# 6 on BigInteger, the same reference install.sh uses where openssl is old.

$ErrorActionPreference = 'Stop'
$DscpRepo = 'ToniBirat7/dscp'
$DscpKeyHex = '__DSCP_RELEASE_KEY_HEX__'

Add-Type -AssemblyName System.Numerics

# Each helper is a closure, made in the order they use each other: a script
# block is dynamically scoped, and called from Test-DscpSignature it would no
# longer see $p, $d or the helpers it calls.
function Get-DscpEd25519 {
    $big = [System.Numerics.BigInteger]
    $p = $big::Pow(2, 255) - 19
    $q = $big::Pow(2, 252) + $big::Parse('27742317777372353535851937790883648493')
    $m = { param($x) $r = $x % $p; if ($r.Sign -lt 0) { $r + $p } else { $r } }.GetNewClosure()
    $inv = { param($x) $big::ModPow((& $m $x), $p - 2, $p) }.GetNewClosure()
    $d = & $m ((-121665) * (& $inv 121666))
    $sqrtM1 = $big::ModPow(2, ($p - 1) / 4, $p)
    $add = {
        param($P, $Q)
        $A = & $m (($P[1] - $P[0]) * ($Q[1] - $Q[0]))
        $B = & $m (($P[1] + $P[0]) * ($Q[1] + $Q[0]))
        $C = & $m (2 * $P[3] * $Q[3] * $d)
        $D = & $m (2 * $P[2] * $Q[2])
        $E = $B - $A; $F = $D - $C; $G = $D + $C; $H = $B + $A
        , @((& $m ($E * $F)), (& $m ($G * $H)), (& $m ($F * $G)), (& $m ($E * $H)))
    }.GetNewClosure()
    $mul = {
        param($s, $P)
        $Q = @([System.Numerics.BigInteger]::Zero, [System.Numerics.BigInteger]::One,
               [System.Numerics.BigInteger]::One, [System.Numerics.BigInteger]::Zero)
        while ($s.Sign -gt 0) {
            if (-not $s.IsEven) { $Q = & $add $Q $P }
            $P = & $add $P $P
            $s = $s / 2
        }
        , $Q
    }.GetNewClosure()
    $recoverX = {
        param($y, $sign)
        if ($y -ge $p) { return $null }
        $x2 = & $m (($y * $y - 1) * (& $inv ($d * $y * $y + 1)))
        if ($x2.IsZero) { if ($sign -eq 1) { return $null } else { return [System.Numerics.BigInteger]::Zero } }
        $x = $big::ModPow($x2, ($p + 3) / 8, $p)
        if (-not (& $m ($x * $x - $x2)).IsZero) { $x = & $m ($x * $sqrtM1) }
        if (-not (& $m ($x * $x - $x2)).IsZero) { return $null }
        if ([int]($x % 2) -ne $sign) { $x = $p - $x }
        $x
    }.GetNewClosure()
    $fromLE = { param([byte[]]$b) [System.Numerics.BigInteger]::new([byte[]]($b + [byte]0)) }.GetNewClosure()
    $decompress = {
        param([byte[]]$b)
        $y = & $fromLE $b
        $sign = [int]($y / $big::Pow(2, 255))
        $y = $y % $big::Pow(2, 255)
        $x = & $recoverX $y $sign
        if ($null -eq $x) { return $null }
        , @($x, $y, [System.Numerics.BigInteger]::One, (& $m ($x * $y)))
    }.GetNewClosure()
    $equal = {
        param($P, $Q)
        (& $m ($P[0] * $Q[2] - $Q[0] * $P[2])).IsZero -and (& $m ($P[1] * $Q[2] - $Q[1] * $P[2])).IsZero
    }.GetNewClosure()
    $gy = & $m (4 * (& $inv 5))
    $gx = & $recoverX $gy 0
    $G = @($gx, $gy, [System.Numerics.BigInteger]::One, (& $m ($gx * $gy)))
    @{ p = $p; q = $q; mul = $mul; add = $add; equal = $equal; decompress = $decompress; fromLE = $fromLE; G = $G }
}

# $true when $sig is the key's signature of $msg; $false when it is not.
function Test-DscpSignature([byte[]]$public, [byte[]]$msg, [byte[]]$sig) {
    if ($public.Length -ne 32 -or $sig.Length -ne 64) { return $false }
    $e = Get-DscpEd25519
    $A = & $e.decompress $public
    $R = & $e.decompress $sig[0..31]
    if ($null -eq $A -or $null -eq $R) { return $false }
    $s = & $e.fromLE ([byte[]]$sig[32..63])
    if ($s -ge $e.q) { return $false }
    $sha = [System.Security.Cryptography.SHA512]::Create()
    $h = (& $e.fromLE $sha.ComputeHash([byte[]]($sig[0..31] + $public + $msg))) % $e.q
    $left = & $e.mul $s $e.G
    $right = & $e.add $R (& $e.mul $h $A)
    & $e.equal $left $right
}

function ConvertFrom-DscpHex([string]$hex) {
    $hex = $hex.Trim()
    [byte[]](0..($hex.Length / 2 - 1) | ForEach-Object { [Convert]::ToByte($hex.Substring($_ * 2, 2), 16) })
}

function Install-Dscp {
    function Say([string]$s) { Write-Host $s }
    function Refuse([string]$why) {
        if ($env:DSCP_INSECURE -eq '1') { Write-Warning "$why (going on: DSCP_INSECURE=1)"; return }
        throw "$why`n       Nothing has been installed. DSCP_INSECURE=1 goes on without the check."
    }

    # D40: x86_64 and Arm; a machine under emulation installs its own build.
    $arch = $null
    try { $arch = [string][System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture } catch { }
    if (-not $arch) { $arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE } }
    $cpu = switch -Regex ($arch) { '^(X64|AMD64)$' { 'x86_64' } '^(Arm64|ARM64)$' { 'aarch64' } default { $null } }
    if (-not $cpu) { throw "unsupported architecture: $arch (x86_64 and aarch64 are built)" }
    $asset = "dscp-worker-$cpu-pc-windows.exe"

    $base = if ($env:DSCP_DIST) { $env:DSCP_DIST }
            elseif ($env:DSCP_VERSION) { "https://github.com/$DscpRepo/releases/download/$($env:DSCP_VERSION)" }
            else { "https://github.com/$DscpRepo/releases/latest/download" }
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("dscp-install-" + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        Say "==> fetching $asset"
        foreach ($name in @($asset, 'SHA256SUMS', 'SHA256SUMS.sig')) {
            $to = Join-Path $tmp $name
            if (Test-Path -LiteralPath $base -PathType Container) {
                $from = Join-Path $base $name
                if (Test-Path -LiteralPath $from) { Copy-Item -LiteralPath $from -Destination $to }
            } else {
                try { Invoke-WebRequest -UseBasicParsing -Uri "$base/$name" -OutFile $to } catch {
                    if ($name -eq $asset) { throw "cannot download $base/${name}: $($_.Exception.Message)" }
                }
            }
        }
        $sums = Join-Path $tmp 'SHA256SUMS'
        $sigFile = Join-Path $tmp 'SHA256SUMS.sig'
        if (-not (Test-Path $sums)) {
            Refuse "this release has no SHA256SUMS; the binary was NOT verified"
        } elseif (-not (Test-Path $sigFile)) {
            Refuse "this release is not signed (no SHA256SUMS.sig)"
        } elseif ($DscpKeyHex -notmatch '^[0-9a-f]{64}$') {
            Refuse "this installer carries no release key (it is the repository's copy, not a release's)"
        } elseif (Test-DscpSignature (ConvertFrom-DscpHex $DscpKeyHex) ([IO.File]::ReadAllBytes($sums)) ([IO.File]::ReadAllBytes($sigFile))) {
            Say "    signature ok"
        } else {
            throw "SIGNATURE VERIFICATION FAILED for SHA256SUMS.`n       This release was signed by another key than the one this installer carries, or its files were altered. Nothing has been installed. Report it before retrying."
        }
        if (Test-Path $sums) {
            $line = Get-Content $sums | Where-Object { ($_ -split '\s+')[-1] -eq $asset } | Select-Object -First 1
            if (-not $line) { throw "SHA256SUMS has no entry for $asset" }
            $want = ($line -split '\s+')[0].ToLower()
            $got = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $tmp $asset)).Hash.ToLower()
            if ($want -ne $got) { throw "checksum mismatch: expected $want, got $got" }
            Say "    checksum ok"
        }

        # Run before it replaces anything: a build that does not start here is
        # not put where a working one was.
        $new = Join-Path $tmp $asset
        $said = & $new version 2>&1
        if ($LASTEXITCODE -ne 0) { throw "the downloaded build does not start on this machine: $said" }
        Say "    $said"

        $dir = if ($env:DSCP_BIN) { $env:DSCP_BIN } else { Join-Path $env:LOCALAPPDATA 'Programs\dscp' }
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        foreach ($name in @('dscp-worker.exe', 'dscp.exe')) {
            $at = Join-Path $dir $name
            # Copied in full beside it first, so a copy that fails or is cut
            # short (antivirus holding the file, a full disk) leaves the
            # working one where it was; a running copy cannot be overwritten,
            # and can be moved aside. The names are the ones the agent's own
            # sweep knows: `.old-<name>-<pid>` is put back if nothing took its
            # place (release review, 2026-11-08).
            $staged = Join-Path $dir ".staging-$name-$PID"
            $aside = Join-Path $dir ".old-$name-$PID"
            Copy-Item -LiteralPath $new -Destination $staged
            if (Test-Path -LiteralPath $at) { Move-Item -Force -LiteralPath $at -Destination $aside }
            try {
                Move-Item -LiteralPath $staged -Destination $at
            } catch {
                if (Test-Path -LiteralPath $aside) { Move-Item -Force -LiteralPath $aside -Destination $at }
                Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath $staged
                throw
            }
            Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath $aside
        }
        Say "==> installed at $dir"

        $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
        if (-not (($userPath -split ';') -contains $dir)) {
            [Environment]::SetEnvironmentVariable('Path', ((@($userPath, $dir) | Where-Object { $_ }) -join ';'), 'User')
            Say "    added to your PATH (a new terminal sees it)"
        }
        if (-not (($env:Path -split ';') -contains $dir)) { $env:Path = "$env:Path;$dir" }

        Say ""
        Say "Next:"
        Say "  dscp doctor            what this machine has, and whether its NVIDIA card can lend"
        Say "  dscp join <link>       the link, or the code, from whoever runs the pool"
        Say "  dscp service install   lend the GPU from every login, with no window to keep open"
        Say ""
        Say "Without an NVIDIA card this machine lends no GPU; it can still hold a pool"
        Say "(dscp service install --coordinator), and chat with and submit jobs to any pool"
        Say "from its web page."
    } finally {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue -LiteralPath $tmp
    }
}

if ($env:DSCP_INSTALL_SELFTEST -eq '1') {
    # For CI: the key and the fixture `cargo test` checks, signed at keygen.
    $root = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
    $key = ConvertFrom-DscpHex (Get-Content (Join-Path $root 'worker\release-key.hex') -Raw)
    $sig = [IO.File]::ReadAllBytes((Join-Path $root 'worker\release-key.selftest.sig'))
    $msg = [Text.Encoding]::ASCII.GetBytes("dscp release key self-test`n")
    $good = Test-DscpSignature $key $msg $sig
    $bad = Test-DscpSignature $key ([Text.Encoding]::ASCII.GetBytes("dscp release key self-test!`n")) $sig
    Write-Host "selftest: good=$good bad=$bad"
    if (-not $good -or $bad) { exit 1 }
    exit 0
}

Install-Dscp
