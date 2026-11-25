package com.swu.ai.faceos.infer

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

/**
 * EdgeFace-XXS 人脸识别（1.245M 参数，112×112 输入，512 维嵌入）。
 *
 * 权重来源：Idiap/EdgeFace-XXS 的 edgeface_xxs.pt（timm edgenext_xx_small 骨架），
 * 由 tools/export_edgeface.py 导出为 ONNX（opset 12）。
 * 预处理：RGB，(px/255 - 0.5) / 0.5 → [-1, 1]。
 *
 * 【操作系统视角】与检测共用同一个 ONNX Runtime 环境，但会话独立、懒加载：
 * 识别是"每 3 帧一次"的低频任务，没必要和检测抢 CPU。
 */
class FaceRecognizer(
    context: Context,
    private val inputSize: Int = InferConfig.REC_INPUT_SIZE,
) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    val loadMs: Long

    init {
        val t0 = System.nanoTime()
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(InferConfig.INTRA_OP_THREADS)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(context.assets.open(InferConfig.MODEL_REC).readBytes(), options)
        inputName = session.inputNames.first()
        loadMs = (System.nanoTime() - t0) / 1_000_000
    }

    /**
     * @param chw 对齐后的 112×112 CHW 字节（0..255，未归一化）
     * @return 512 维嵌入（**未做 L2 归一化**，由 FaceMatcher 统一归一化后算余弦）
     */
    fun embed(chw: ByteArray): FloatArray {
        val planeSize = inputSize * inputSize
        if (chw.size != 3 * planeSize) return FloatArray(512)

        val buffer = FloatBuffer.allocate(3 * planeSize)
        for (i in 0 until 3 * planeSize) {
            // EdgeFace 用 (px/255 - 0.5)/0.5 等价于 (px - 127.5)/127.5
            buffer.put(i, ((chw[i].toInt() and 0xFF) - 127.5f) / 127.5f)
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
                val arr = result.get(0).value as Array<FloatArray>
                return arr[0].copyOf()
            } finally {
                result.close()
            }
        } finally {
            tensor.close()
        }
    }

    fun close() = session.close()
}
