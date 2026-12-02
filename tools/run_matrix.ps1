$ErrorActionPreference = "Continue"
$adb = "D:\AndroidSdk\platform-tools\adb.exe"
$pkg = "com.swu.ai.faceos"
$global:dev = "172.20.123.24:45181"
$sum = "/sdcard/Android/data/$pkg/files/bench/bench_summary.csv"

function Ensure-Device {
    $state = (& $adb -s $global:dev get-state 2>$null | Select-Object -First 1)
    if ($state -eq "device") { return $true }
    & $adb disconnect $global:dev 2>$null | Out-Null
    $line = (& $adb mdns services 2>$null | Select-String "_adb-tls-connect._tcp" | Select-Object -First 1)
    if ($null -ne $line) {
        $port = ($line.ToString() -split ":")[-1].Trim()
        $global:dev = "172.20.123.24:$port"
        & $adb connect $global:dev 2>$null | Out-Null
        Start-Sleep -Seconds 2
        $s2 = (& $adb -s $global:dev get-state 2>$null | Select-Object -First 1)
        if ($s2 -eq "device") { Write-Output "    重连 $global:dev"; return $true }
    }
    return $false
}

function Get-Rows {
    $out = & $adb -s $global:dev shell "wc -l < $sum 2>/dev/null" 2>$null
    $n = ($out | Select-Object -First 1) -replace "[^\d]", ""
    if ([string]::IsNullOrWhiteSpace($n)) { return 0 }
    return [int]$n
}

$configs = @(
    "fp32_t4_cpu_2proc_q1",
    "int8_t4_cpu_2proc_q1",
    "fp32_t1_cpu_2proc_q1",
    "fp32_t2_cpu_2proc_q1",
    "int8_t2_cpu_2proc_q1",
    "fp32_t4_nnapi_2proc_q1",
    "int8_t4_nnapi_2proc_q1",
    "fp32_t4_cpu_1proc_q1",
    "int8_t4_cpu_1proc_q1",
    "fp32_t4_cpu_2proc_q1_det640",
    "int8_t4_cpu_2proc_q1_det640"
)

if (-not (Ensure-Device)) { Write-Output "设备不可用，退出"; exit 1 }

Write-Output "=== 安装 ==="
& $adb -s $global:dev install -r --no-streaming "D:\AndroidProject\app\build\outputs\apk\debug\app-debug.apk" 2>&1 | Select-Object -Last 1
if (-not (Ensure-Device)) { Write-Output "安装后设备丢失，退出"; exit 1 }
& $adb -s $global:dev shell "rm -rf /sdcard/Android/data/$pkg/files/bench"

$before = 0
$i = 0
foreach ($c in $configs) {
    $i++
    if (-not (Ensure-Device)) { Write-Output "[$i] 设备失联，跳过 $c"; continue }
    Write-Output "[$i/$($configs.Count)] $c"
    & $adb -s $global:dev shell "am force-stop $pkg" 2>$null | Out-Null
    Start-Sleep -Milliseconds 400
    & $adb -s $global:dev shell "am start -n $pkg/.MainActivity --ez bench true --es cfg '$c' --ei rounds 50 --ei warmup 5" 2>$null | Out-Null

    $ok = $false
    for ($t = 0; $t -lt 45; $t++) {
        Start-Sleep -Seconds 1
        if (-not (Ensure-Device)) { break }
        if ((Get-Rows) -gt $before) { $ok = $true; break }
    }
    if ($ok) {
        $before = Get-Rows
        Write-Output "    OK ($before 行)"
    } else {
        Write-Output "    FAIL 或超时"
        & $adb -s $global:dev shell "logcat -d -t 300" 2>&1 | Select-String "BenchRunner|FATAL|AndroidRuntime" | Select-Object -Last 5
    }
    Start-Sleep -Milliseconds 600
}

if (Ensure-Device) {
    & $adb -s $global:dev pull "/sdcard/Android/data/$pkg/files/bench/." "D:\AndroidProject\bench\" 2>&1 | Select-Object -Last 1
}
Write-Output "=== 完成 ==="
Get-Content "D:\AndroidProject\bench\bench_summary.csv" -ErrorAction SilentlyContinue
