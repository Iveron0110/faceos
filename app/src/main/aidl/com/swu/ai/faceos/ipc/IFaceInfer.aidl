// FaceOS 跨进程推理接口（Binder / AIDL）
//
// 【操作系统视角 · 进程与 IPC】
//   主进程 :main  负责 CameraX 采集、对齐裁剪、UI 渲染
//   AI 进程 :ai   只负责 ONNX Runtime 推理，崩溃/GC 抖动不拖累 UI
//   一次调用 = 一次 Binder 事务（数据经内核缓冲区拷贝一次）
//
// 三个模型的输入统一约定为"CHW 三平面字节"（长度 3*S*S，值域 0..255），
// 归一化挪到服务端做，主进程只搬运字节，Binder 事务体积是 float[] 的 1/4。

package com.swu.ai.faceos.ipc;

interface IFaceInfer {
    /**
     * 人脸检测（SCRFD，320×320）。
     * 返回：[0]=服务端耗时ms [1]=人脸个数n，之后每张脸 15 个 float：
     *       x1,y1,x2,y2,score, 5 个关键点(x,y)，坐标在模型输入空间
     */
    float[] detect(in byte[] chwRgb, int inputSize);

    /** 人脸识别（EdgeFace-XXS，112×112）→ 512 维嵌入，未归一化 */
    float[] embed(in byte[] chwRgb, int inputSize);

    /** 静默活体（MiniFASNetV2，80×80）→ 3 类 softmax 概率，下标 1 为真人 */
    float[] liveness(in byte[] chwRgb, int inputSize);

    /** 服务所在进程的 PID，用于在调试页证明"真的跑在另一个进程里" */
    int servicePid();

    /** 三个模型的加载耗时（ms），0 表示尚未加载 */
    long modelLoadMs();

    /**
     * 检测会话实际生效的执行后端："CPU" / "NNAPI"。
     * 必须由服务自己上报，而不是主进程猜 —— NNAPI 在算子不支持时会静默回落到 CPU，
     * 报告里写"已启用 NNAPI 加速"必须有这个字段作证。
     */
    String provider();
}
