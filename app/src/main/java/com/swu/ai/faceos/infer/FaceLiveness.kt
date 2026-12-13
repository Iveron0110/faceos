package com.swu.ai.faceos.infer

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.exp

/**
 * MiniFASNetV2 静默活体检测（80×80 输入，3 类输出）。
 *
 * 权重来源：hf-mirror 上的 garciafido/minifasnet-v2-anti-spoofing-onnx（1.66MB，opset 11）。
 * 结构来自 MiniVision 的 Silent-Face-Anti-Spoofing：输出 [batch,3]，0/2 是两类翻拍（打印、回放），1 是真人。
 * 输入约定：**0~255 的 BGR**（见 [InferConfig.LIVENESS_REAL_INDEX] 处的复测记录）。
 * 取 softmax 后第 1 类的概率作为"真人置信度"。
 */
class FaceLiveness(
    context: Context,
    private val inputSize: Int = InferConfig.LIVENESS_INPUT_SIZE,
    private val cfg: EngineConfig = EngineSettings.load(context),
) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    val loadMs: Long
    var actualProvider: String = "CPU"
        private set

    /**
     * "真人"的类别下标。
     *
     * 两种输入约定下模型的类别顺序不同（2026-12-09 用官方 T/F 样张逐一核对过）：
     *   0~1 RGB  → 真人落在下标 2（但此时三类输入输出几乎相同，等于恒判真人）
     *   0~255 BGR → 真人落在下标 1，翻拍落 0/2，官方样张上可正确区分
     */
    private val realIndex = if (cfg.livenessRaw) InferConfig.LIVENESS_REAL_INDEX_RAW else InferConfig.LIVENESS_REAL_INDEX

    init {
        val t0 = System.nanoTime()
        val (s, provider) = createSession(env, context.assets.open(cfg.livenessModelPath()).readBytes(), cfg)
        session = s
        actualProvider = provider
        inputName = session.inputNames.first()
        loadMs = (System.nanoTime() - t0) / 1_000_000
    }

    /** @return 3 个类的概率（和为 1） */
    fun scores(chw: ByteArray): FloatArray {
        val planeSize = inputSize * inputSize
        if (chw.size != 3 * planeSize) return FloatArray(3)

        val buffer = FloatBuffer.allocate(3 * planeSize)
        // 两种输入约定（cfg.livenessRaw 切换）：
        //   默认 0~1 RGB —— 与旧实现一致，三类样本上都输出 ~0.994 同一类（恒判真人，已实测）
        //   lv255 0~255 BGR —— 按官方权重校正后的约定，官方 T/F 样张上真人 0.9996 / 翻拍 0.012
        // 像素缓冲本身是 RGB，BGR 约定时在这里翻转通道（R→下标 2、B→下标 0）。
        val raw = cfg.livenessRaw
        for (c in 0 until 3) {
            val dst = (if (raw) 2 - c else c) * planeSize
            val src = c * planeSize
            for (i in 0 until planeSize) {
                val v = (chw[src + i].toInt() and 0xFF).toFloat()
                buffer.put(dst + i, if (raw) v else v / 255.0f)
            }
        }
        buffer.rewind()

        val tensor = OnnxTensor.createTensor(
            env,
            buffer,
            longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong()),
        )
        try {
            val result = session.run(mapOf(inputName to tensor))
            try {
                val logits = (result.get(0).value as Array<FloatArray>)[0]
                return softmax(logits)
            } finally {
                result.close()
            }
        } finally {
            tensor.close()
        }
    }

    /** 真人概率 */
    fun realScore(chw: ByteArray): Float = scores(chw)[realIndex]

    private fun softmax(logits: FloatArray): FloatArray {
        val maxLogit = logits.max()
        val exps = logits.map { exp((it - maxLogit).toDouble()).toFloat() }
        val sum = exps.sum()
        return exps.map { it / sum }.toFloatArray()
    }

    fun close() = session.close()
}
