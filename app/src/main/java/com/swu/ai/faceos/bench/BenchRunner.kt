package com.swu.ai.faceos.bench

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.SystemClock
import android.util.Log
import com.swu.ai.faceos.infer.EngineConfig
import com.swu.ai.faceos.infer.FaceAligner
import com.swu.ai.faceos.infer.InferConfig
import com.swu.ai.faceos.infer.Preprocessor
import com.swu.ai.faceos.ipc.IInferEngine
import com.swu.ai.faceos.ipc.LocalEngine
import com.swu.ai.faceos.ipc.RemoteEngine
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * 自动化基准：用 assets 里的固定人脸图，对同一组配置反复跑三阶段推理，落 CSV。
 *
 * 【为什么要独立于相机】
 * 指南要求"测试时应固定手机型号、系统版本、运行时、模型及输入尺寸、测试流程等条件"。
 * 靠人举手机取数，姿态/光照/距离每次都变，跨配置的差值里混进了大量噪声，
 * 没法把"INT8 省了多少"和"手抖了多少"分开。固定输入能把变量收敛到只剩被测的那一个。
 *
 * 【指标口径】
 *   - 时延单位 ms，取 P50/P95/均值：P50 看典型体验，P95 看抖动（UI 卡顿主要来自尾部）
 *   - CPU 用 /proc/<pid>/stat 的 utime+stime 差值 / 墙钟，即"这段时间里平均占了几个核"
 *   - 内存用 VmRSS，双进程模式分别记主进程与 :ai 进程，才能反映"多一个进程的真实代价"
 */
class BenchRunner(
    private val ctx: Context,
    private val cfg: EngineConfig,
) {
    companion object {
        private const val TAG = "BenchRunner"
        const val ASSET_IMG = "bench/bench_face.png"
    }

    private fun loadBitmap(): Bitmap? = runCatching {
        ctx.assets.open(ASSET_IMG).use { BitmapFactory.decodeStream(it) }
    }.getOrNull()

    /** @return 生成的 CSV 文件；失败返回 null */
    fun run(rounds: Int = 60, warmup: Int = 5): File? {
        val bmp = loadBitmap() ?: run {
            Log.e(TAG, "基准图缺失 $ASSET_IMG")
            return null
        }
        val engine = if (cfg.singleProcess) LocalEngine(ctx, cfg) else RemoteEngine(ctx, cfg)

        val tLoad0 = SystemClock.elapsedRealtime()
        engine.start()
        if (!waitReady(engine, 25_000)) {
            Log.e(TAG, "引擎未就绪，放弃本次基准")
            engine.release()
            return null
        }
        val readyMs = SystemClock.elapsedRealtime() - tLoad0
        // 再等模型会话真正加载完（:ai 里是懒加载，第一次 detect 才建），
        // 加载完才读 modelLoadMs / provider，否则这两列永远是 0 和"未加载"
        runCatching { engine.detect(ByteArray(3 * cfg.detInputSize * cfg.detInputSize), cfg.detInputSize, 1f) }
        Thread.sleep(120)
        val loadMsReal = engine.modelLoadMs
        val providerReal = engine.provider

        val detChw = Preprocessor.letterboxChw(bmp, cfg.detInputSize)
        val cpu0 = readCpuMs(engine)
        val wall0 = SystemClock.elapsedRealtime()

        // ---------- 预热 ----------
        repeat(warmup) { engine.detect(detChw.chw, cfg.detInputSize, detChw.scale) }

        // ---------- 检测 ----------
        val detMs = LongArray(rounds)
        var faces = 0
        var topScore = 0f
        var lastFaces = emptyList<com.swu.ai.faceos.infer.DetectedFace>()
        for (i in 0 until rounds) {
            val t = SystemClock.elapsedRealtimeNanos()
            val r = engine.detect(detChw.chw, cfg.detInputSize, detChw.scale)
            detMs[i] = (SystemClock.elapsedRealtimeNanos() - t) / 1_000_000
            lastFaces = r.faces
        }
        faces = lastFaces.size
        topScore = lastFaces.maxOfOrNull { it.score } ?: 0f

        val face = FaceAligner.largest(lastFaces) ?: run {
            Log.e(TAG, "基准图上没检出人脸，无法继续识别/活体")
            engine.release()
            return null
        }

        // ---------- 识别 ----------
        val aligned = FaceAligner.alignForRecognition(bmp, face)
        val recMs = LongArray(rounds)
        var embNorm = 0f
        if (aligned != null) {
            val recChw = Preprocessor.letterboxChw(aligned, InferConfig.REC_INPUT_SIZE).chw
            repeat(warmup) { engine.embed(recChw, InferConfig.REC_INPUT_SIZE) }
            for (i in 0 until rounds) {
                val t = SystemClock.elapsedRealtimeNanos()
                val e = engine.embed(recChw, InferConfig.REC_INPUT_SIZE)
                recMs[i] = (SystemClock.elapsedRealtimeNanos() - t) / 1_000_000
                if (i == 0) embNorm = kotlin.math.sqrt(e.sumOf { (it * it).toDouble() }).toFloat()
            }
            aligned.recycle()
        }

        // ---------- 活体 ----------
        val crop = FaceAligner.cropForLiveness(bmp, face)
        val livChw = Preprocessor.letterboxChw(crop, InferConfig.LIVENESS_INPUT_SIZE).chw
        crop.recycle()
        repeat(warmup) { engine.liveness(livChw, InferConfig.LIVENESS_INPUT_SIZE) }
        val livMs = LongArray(rounds)
        var realScore = 0f
        for (i in 0 until rounds) {
            val t = SystemClock.elapsedRealtimeNanos()
            val p = engine.liveness(livChw, InferConfig.LIVENESS_INPUT_SIZE)
            livMs[i] = (SystemClock.elapsedRealtimeNanos() - t) / 1_000_000
            if (i == 0) realScore = p.getOrElse(InferConfig.LIVENESS_REAL_INDEX) { 0f }
        }

        val cpuMs = readCpuMs(engine) - cpu0
        val wallMs = SystemClock.elapsedRealtime() - wall0
        val cpuPct = if (wallMs > 0) cpuMs * 100f / wallMs else 0f

        // ---------- 落盘 ----------
        val dir = File(ctx.getExternalFilesDir(null) ?: ctx.filesDir, "bench").apply { mkdirs() }
        val ts = SimpleDateFormat("MMdd_HHmmss", Locale.US).format(Date())
        val tag = cfg.tag()

        val detail = File(dir, "bench_${tag}_$ts.csv")
        detail.bufferedWriter().use { w ->
            w.write("tag,stage,idx,ms\n")
            fun dump(stage: String, arr: LongArray) {
                arr.forEachIndexed { i, v -> w.write("$tag,$stage,$i,$v\n") }
            }
            dump("detect", detMs); dump("embed", recMs); dump("liveness", livMs)
        }

        val summary = File(dir, "bench_summary.csv")
        val headerNeeded = !summary.exists()
        summary.appendText(buildString {
            if (headerNeeded) {
                append("tag,mode,provider,threads,quantized,nnapi,inFlight,detSize,detectEvery,")
                append("readyMs,loadMs,detP50,detP95,detMean,embP50,embP95,embMean,livP50,livP95,livMean,")
                append("faces,topScore,embNorm,realScore,cpuPct,rssMainKB,rssAiKB,ts\n")
            }
            append("$tag,${if (cfg.singleProcess) "1proc" else "2proc"},$providerReal,")
            append("${cfg.threads},${cfg.quantized},${cfg.useNnapi},${cfg.inFlight},${cfg.detInputSize},${cfg.detectEvery},")
            append("$readyMs,$loadMsReal,")
            append("${pct(detMs, 0.50f)},${pct(detMs, 0.95f)},${mean(detMs)},")
            append("${pct(recMs, 0.50f)},${pct(recMs, 0.95f)},${mean(recMs)},")
            append("${pct(livMs, 0.50f)},${pct(livMs, 0.95f)},${mean(livMs)},")
            append("$faces,${"%.4f".format(topScore)},${"%.4f".format(embNorm)},${"%.4f".format(realScore)},")
            append("${"%.1f".format(cpuPct)},${rssKb(android.os.Process.myPid())},")
            append("${if (engine.isRemote) rssKb(engine.enginePid) else -1},")
            append("$ts\n")
        })

        Log.i(TAG, "bench 完成 $tag: detP50=${pct(detMs, .5f)} embP50=${pct(recMs, .5f)} livP50=${pct(livMs, .5f)} real=$realScore")
        engine.release()
        return detail
    }

    private fun waitReady(engine: IInferEngine, timeoutMs: Long): Boolean {
        val t0 = SystemClock.elapsedRealtime()
        while (SystemClock.elapsedRealtime() - t0 < timeoutMs) {
            if (engine.ready) return true
            Thread.sleep(100)
        }
        return false
    }

    /** 读进程累计 CPU 时间（utime+stime，USER_HZ=100 → 10ms/ticks） */
    private fun readCpuMs(engine: IInferEngine): Long {
        val pids = if (engine.isRemote) intArrayOf(android.os.Process.myPid(), engine.enginePid)
        else intArrayOf(android.os.Process.myPid())
        return pids.sumOf { cpuMsOf(it) }
    }

    private fun cpuMsOf(pid: Int): Long {
        if (pid <= 0) return 0
        return runCatching {
            val txt = File("/proc/$pid/stat").readText()
            // comm 可能含空格与括号，必须从最后一个 ')' 之后再切字段
            val rest = txt.substring(txt.lastIndexOf(')') + 2).split(" ")
            val utime = rest[11].toLong()
            val stime = rest[12].toLong()
            (utime + stime) * 10
        }.getOrDefault(0)
    }

    private fun rssKb(pid: Int): Long {
        if (pid <= 0) return -1
        return runCatching {
            File("/proc/$pid/status").readLines()
                .firstOrNull { it.startsWith("VmRSS:") }
                ?.filter { it.isDigit() }?.toLong() ?: -1
        }.getOrDefault(-1)
    }

    private fun mean(a: LongArray): Long = if (a.isEmpty()) 0 else a.sum() / a.size

    private fun pct(a: LongArray, p: Float): Long {
        if (a.isEmpty()) return 0
        val s = a.sorted()
        val idx = ((s.size - 1) * p).toInt().coerceIn(0, s.size - 1)
        return s[idx]
    }
}
