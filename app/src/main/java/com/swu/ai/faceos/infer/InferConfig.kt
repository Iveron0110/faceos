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
     * 旧输入约定（0~1 RGB）下"真人"的类别下标。
     *
     * 2026-12-09 三类样本（真人 / 纸质证件照 / 屏幕回放）实测：该约定下三类输出
     * 全部落在下标 2、概率都是 0.994 左右 —— 等于恒判真人。
     * 用官方 2.7_80x80_MiniFASNetV2.pth 重新导出、在官方样张（T 真人 / F 翻拍）上扫描
     * 尺度与通道序后确认：权重训练时吃的是 **0~255 的 BGR**（conv1 的 BN running_var 均值 923，
     * 也印证激活量级按 0~255 标定），此时真人类 = 下标 1。
     * 所以本常量只服务旧的 0~1 路径；0~255 BGR 路径用 [LIVENESS_REAL_INDEX_RAW]。
     */
    const val LIVENESS_REAL_INDEX = 2

    /** 0~255 BGR 输入约定下的"真人"类别下标（见 [LIVENESS_REAL_INDEX] 的复测记录） */
    const val LIVENESS_REAL_INDEX_RAW = 1

    /** ONNX Runtime CPU EP 线程数 = 大核数 */
    const val INTRA_OP_THREADS = 4

    /** 模型资源目录（放在 app/src/main/assets/models/） */
    const val MODEL_DIR = "models"

    const val MODEL_DET = "$MODEL_DIR/scrfd_500m_kps.onnx"
    const val MODEL_REC = "$MODEL_DIR/edgeface_xxs.onnx"
    const val MODEL_LIVENESS = "$MODEL_DIR/minifasnet_v2.onnx"
}
