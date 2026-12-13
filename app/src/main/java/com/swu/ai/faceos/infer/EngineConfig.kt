package com.swu.ai.faceos.infer

import android.content.Context

/**
 * 一次运行（一次对照实验）的全部可调参数。
 *
 * 设计意图：第 7 周要求"模型侧 + 系统侧"各至少一项优化并做前后对照。
 * 如果每换一组参数都要改代码重新编译安装，真机对照根本做不完（一次 build+install 一两分钟）。
 * 所以把所有可变量收敛到这里，运行时从 SharedPreferences 读，用 adb 改 XML 就能切换，
 * 一次装机跑完整张矩阵 —— 同时保证"同一台机器、同一份代码、同一个模型输入"，
 * 这正是指南里"测试时应固定手机型号、系统版本、运行时、模型及输入尺寸"的要求。
 */
data class EngineConfig(
    /** true = 走 models/int8/ 下的量化模型；false = FP32 原模型 */
    val quantized: Boolean = false,
    /** ONNX Runtime intra-op 线程数（决定参与计算的 CPU 核数） */
    val threads: Int = InferConfig.INTRA_OP_THREADS,
    /** true = 尝试挂 NNAPI EP（设备不支持时自动回落到 CPU） */
    val useNnapi: Boolean = false,
    /** true = 单进程直调（不 bind :ai），false = 双进程 Binder */
    val singleProcess: Boolean = false,
    /** 在途帧上限：1 = 有界丢帧；0 = 不限流（对照用，会积压延迟） */
    val inFlight: Int = 1,
    /** 每 N 帧才做一次检测（跳帧）；1 = 每帧都算 */
    val detectEvery: Int = 2,
    /** 模型输入尺寸（检测），用于分辨率对照 */
    val detInputSize: Int = InferConfig.DET_INPUT_SIZE,
    /**
     * 活体输入约定：true = 0~255 BGR（**默认**，与权重训练分布一致，三类样本可分）；
     * false = 0~1 RGB（旧实现，模型在本机恒判真人，仅留作现场对照误判样例）。
     * 用 cfg 串里的 `lv01` 可切回旧约定。
     */
    val livenessRaw: Boolean = true,
) {
    /** 用于 CSV 与界面标注的短标签 */
    fun tag(): String = buildString {
        append(if (quantized) "int8" else "fp32")
        append("_t").append(threads)
        append(if (useNnapi) "_nnapi" else "_cpu")
        append(if (singleProcess) "_1proc" else "_2proc")
        append("_q").append(inFlight)
        append("_det").append(detInputSize)
        if (detectEvery > 1) append("_skip").append(detectEvery)
        if (livenessRaw) append("_lv255") else append("_lv01")
    }

    fun detModelPath(): String =
        if (quantized) "${InferConfig.MODEL_DIR}/int8/scrfd_500m_kps_int8.onnx" else InferConfig.MODEL_DET

    fun recModelPath(): String =
        if (quantized) "${InferConfig.MODEL_DIR}/int8/edgeface_xxs_int8.onnx" else InferConfig.MODEL_REC

    fun livenessModelPath(): String =
        if (quantized) "${InferConfig.MODEL_DIR}/int8/minifasnet_v2_int8.onnx" else InferConfig.MODEL_LIVENESS

    /**
     * 特征来源指纹：识别模型文件名 + 输入尺寸。
     * 人脸库里存的是这个模型算出来的向量，换档必须换库，否则本人会被判成陌生人。
     */
    fun featureFingerprint(): String =
        recModelPath().substringAfterLast('/') + "@" + InferConfig.REC_INPUT_SIZE
}

/**
 * 参数落盘：SharedPreferences("engine")。
 *
 * 用 SharedPreferences 而不是系统属性，是因为 adb 可以直接改 XML 文件：
 *   adb shell run-as com.swu.ai.faceos \
 *     sed -i 's/value="true"/value="false"/' shared_prefs/engine.xml
 * （更稳的做法是 `am start --es cfg "int8_t4_cpu_2proc_q1"` 传一个串，见 MainActivity）
 */
object EngineSettings {
    const val PREF = "engine"

    const val K_QUANT = "quantized"
    const val K_THREADS = "threads"
    const val K_NNAPI = "nnapi"
    const val K_SINGLE = "singleProcess"
    const val K_INFLIGHT = "inFlight"
    const val K_SKIP = "detectEvery"
    const val K_DETSIZE = "detInputSize"
    const val K_LVRAW = "livenessRaw"

    fun load(ctx: Context): EngineConfig {
        val p = ctx.getSharedPreferences(PREF, Context.MODE_PRIVATE)
        return EngineConfig(
            quantized = p.getBoolean(K_QUANT, false),
            threads = p.getInt(K_THREADS, InferConfig.INTRA_OP_THREADS),
            useNnapi = p.getBoolean(K_NNAPI, false),
            singleProcess = p.getBoolean(K_SINGLE, false),
            inFlight = p.getInt(K_INFLIGHT, 1),
            detectEvery = p.getInt(K_SKIP, 2),
            detInputSize = p.getInt(K_DETSIZE, InferConfig.DET_INPUT_SIZE),
            livenessRaw = p.getBoolean(K_LVRAW, true),
        )
    }

    fun save(ctx: Context, cfg: EngineConfig) {
        ctx.getSharedPreferences(PREF, Context.MODE_PRIVATE).edit()
            .putBoolean(K_QUANT, cfg.quantized)
            .putInt(K_THREADS, cfg.threads)
            .putBoolean(K_NNAPI, cfg.useNnapi)
            .putBoolean(K_SINGLE, cfg.singleProcess)
            .putInt(K_INFLIGHT, cfg.inFlight)
            .putInt(K_SKIP, cfg.detectEvery)
            .putInt(K_DETSIZE, cfg.detInputSize)
            .putBoolean(K_LVRAW, cfg.livenessRaw)
            .apply()
    }

    /** 从命令行串解析，例如 "int8_t2_cpu_1proc_q0_det320" */
    fun parse(s: String): EngineConfig {
        var c = EngineConfig()
        s.split("_").forEach { tok ->
            when {
                tok == "int8" -> c = c.copy(quantized = true)
                tok == "fp32" -> c = c.copy(quantized = false)
                tok == "nnapi" -> c = c.copy(useNnapi = true)
                tok == "cpu" -> c = c.copy(useNnapi = false)
                tok == "1proc" -> c = c.copy(singleProcess = true)
                tok == "2proc" -> c = c.copy(singleProcess = false)
                tok.length > 1 && tok[0] == 't' && tok.drop(1).toIntOrNull() != null ->
                    c = c.copy(threads = tok.drop(1).toInt())
                tok.length > 1 && tok[0] == 'q' && tok.drop(1).toIntOrNull() != null ->
                    c = c.copy(inFlight = tok.drop(1).toInt())
                tok.startsWith("det") && tok.drop(3).toIntOrNull() != null ->
                    c = c.copy(detInputSize = tok.drop(3).toInt())
                tok.startsWith("skip") && tok.drop(4).toIntOrNull() != null ->
                    c = c.copy(detectEvery = tok.drop(4).toInt())
                tok == "lv255" -> c = c.copy(livenessRaw = true)
                tok == "lv01" -> c = c.copy(livenessRaw = false)
            }
        }
        return c
    }
}

