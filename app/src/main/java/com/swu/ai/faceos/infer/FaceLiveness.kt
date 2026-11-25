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
 * 结构来自 MiniVision 的 Silent-Face-Anti-Spoofing：输出 [batch,3]
 * 类别约定（沿用官方训练标签）：0=翻拍(print/replay 类)，1=真人(real)，2=翻拍另一类。
 * 取 softmax 后第 1 类的概率作为"真人置信度"。
 */
class FaceLiveness(
    context: Context,
    private val inputSize: Int = InferConfig.LIVENESS_INPUT_SIZE,
) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    val loadMs: Long

    /**
     * "真人"的类别下标。
     *
     * 官方仓库（Silent-Face-Anti-Spoofing）按 0=fake/1=real/2=fake 训练，但这个
     * ONNX 导出权重的标签顺序不是官方那一套 —— 离线实测：真实活体人脸在该模型上
     * logits ≈ [-3.70, -0.79, 4.49]（softmax [0.0003, 0.005, 0.994]），
     * 换 RGB/BGR、对齐图/裁剪图结论一致 ⇒ 本权重 **real = 下标 2**。
     * （原按 1 取，真机上一直是 0%，就是这么来的；这条也写进报告"故障分析"。）
     */
    private val realIndex = InferConfig.LIVENESS_REAL_INDEX

    init {
        val t0 = System.nanoTime()
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(context.assets.open(InferConfig.MODEL_LIVENESS).readBytes(), options)
        inputName = session.inputNames.first()
        loadMs = (System.nanoTime() - t0) / 1_000_000
    }

    /** @return 3 个类的概率（和为 1） */
    fun scores(chw: ByteArray): FloatArray {
        val planeSize = inputSize * inputSize
        if (chw.size != 3 * planeSize) return FloatArray(3)

        val buffer = FloatBuffer.allocate(3 * planeSize)
        for (i in 0 until 3 * planeSize) {
            // MiniFASNet 输入用 ToTensor()，即 0..1 的 RGB
            buffer.put(i, (chw[i].toInt() and 0xFF) / 255.0f)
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
