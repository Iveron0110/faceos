package com.swu.ai.faceos.infer

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.util.Log

/**
 * 会话创建的统一入口，负责把 EngineConfig 翻译成 SessionOptions。
 *
 * 关于 NNAPI：Android Neural Networks API 通过厂商驱动把算子下发到 NPU/DSP。
 * 它有两条硬限制，正好是本项目会撞上的：
 *   1. 只支持一部分算子，不支持的会由 ORT 自动切回 CPU（所以"挂了 NNAPI"不等于"全程走 NPU"）；
 *   2. 对动态 shape 支持差（MiniFASNet 的输入是动态 batch）。
 * 因此这里的策略是"能建就建，建不了如实回落"，并在 [actualProvider] 里记录真实结果，
 * 报告里不能写"已启用 NNAPI 加速"这种没有证据的话。
 */
internal fun createSession(
    env: OrtEnvironment,
    modelBytes: ByteArray,
    cfg: EngineConfig,
): Pair<OrtSession, String> {
    fun options(): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(cfg.threads)
        setInterOpNumThreads(1)
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    }

    if (cfg.useNnapi) {
        val nn = options()
        try {
            nn.addNnapi()
            val s = env.createSession(modelBytes, nn)
            Log.i("FaceOS/session", "NNAPI 会话创建成功 threads=${cfg.threads}")
            return s to "NNAPI"
        } catch (t: Throwable) {
            Log.w("FaceOS/session", "NNAPI 不可用，回落 CPU: ${t.javaClass.simpleName} ${t.message}")
            runCatching { nn.close() }
        }
    }
    val cpu = options()
    val s = env.createSession(modelBytes, cpu)
    return s to "CPU"
}
