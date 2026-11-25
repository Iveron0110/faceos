package com.swu.ai.faceos.infer

/**
 * 三类模型的部署参数（第 1 周"模型对比表"的落地版）。
 *
 * 【选型依据】OPPO Reno12 / 天玑 8250 星速版：
 *   1×Cortex-A78@3.1GHz + 3×A78@3.0GHz + 4×Cortex-A55@2.0GHz，4MB L3
 *   → 大核只有 4 个，INTRA_OP_THREADS 取 4，正好铺满大核；取 8 会让 A55 参与 barrier 同步而拖慢 P50。
 */
object InferConfig {

    /** 人脸检测 SCRFD-500M-KPS：输入 320×320（前置自拍人脸占比大，640 属算力浪费） */
    const val DET_INPUT_SIZE = 320

    /** 检测框置信度阈值 */
    const val DET_SCORE_THRESHOLD = 0.5f

    /** NMS IoU 阈值 */
    const val DET_NMS_THRESHOLD = 0.4f

    /** 人脸识别 EdgeFace-XXS：112×112 */
    const val REC_INPUT_SIZE = 112

    /** 活体检测 MiniFASNetV2：80×80，crop 缩放 2.7 */
    const val LIVENESS_INPUT_SIZE = 80
    const val LIVENESS_CROP_SCALE = 2.7f

    /**
     * 本 ONNX 权重里"真人"的类别下标（离线实测：真脸 logits≈[-3.70,-0.79,4.49]，softmax 第 2 类 0.994）。
     * 官方仓库是 1，这个导出权重不是 —— UI 与推理必须都用这个常量，别再各写各的。
     */
    const val LIVENESS_REAL_INDEX = 2

    /** ONNX Runtime CPU EP 线程数 = 大核数 */
    const val INTRA_OP_THREADS = 4

    /** 模型资源目录（放在 app/src/main/assets/models/） */
    const val MODEL_DIR = "models"

    const val MODEL_DET = "$MODEL_DIR/scrfd_500m_kps.onnx"
    const val MODEL_REC = "$MODEL_DIR/edgeface_xxs.onnx"
    const val MODEL_LIVENESS = "$MODEL_DIR/minifasnet_v2.onnx"
}
