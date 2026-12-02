$ErrorActionPreference = "Continue"
$adb = "D:\AndroidSdk\platform-tools\adb.exe"
$dev = "172.20.123.24:38605"
$pkg = "com.swu.ai.faceos"
$sum = "/sdcard/Android/data/$pkg/files/bench/bench_summary.csv"

# 参数矩阵：模型(FP32/INT8) × 线程(1/2/4) × 后端(CPU/NNAPI) × 进程(单/双) × 分辨率(320/640)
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

function Get-Rows {
    $out = & $adb -s $dev shell "wc -l < $sum 2>/dev/null" 2>$null
    $n = ($out | Select-Object -First 1) -replace "[^\d]", ""
    if ([string]::IsNullOrWhiteSpace($n)) { return 0 }
    return [int]$n
}

& $adb connect $dev | Out-Null
$before = Get-Rows
Write-Output "起始行数=$before"

$i = 0
foreach ($c in $configs) {
    $i++
    Write-Output "[$i/$($configs.Count)] $c"
    & $adb -s $dev shell "am force-stop $pkg" | Out-Null
    Start-Sleep -Milliseconds 500
    & $adb -s $dev shell "am start -n $pkg/.MainActivity --ez bench true --es cfg '$c' --ei rounds 50 --ei warmup 5" | Out-Null

    $ok = $false
    for ($t = 0; $t -lt 60; $t++) {
        Start-Sleep -Seconds 1
        if ((Get-Rows) -gt $before) { $ok = $true; break }
    }
    if ($ok) {
        $before = Get-Rows
        Write-Output "    OK (累计 $before 行)"
    } else {
        Write-Output "    TIMEOUT/FAIL，抓日志"
        & $adb -s $dev shell "logcat -d -t 200" 2>&1 | Select-String "BenchRunner|FATAL|Exception" | Select-Object -Last 6
    }
    Start-Sleep -Milliseconds 800
}

Write-Output "=== 全部完成，回传 ==="
New-Item -ItemType Directory -Force "D:\AndroidProject\bench" | Out-Null
& $adb -s $dev pull "/sdcard/Android/data/$pkg/files/bench/." "D:\AndroidProject\bench\"
Get-ChildItem "D:\AndroidProject\bench" -Filter "*.csv" -ErrorAction SilentlyContinue | Select-Object Name, Length

