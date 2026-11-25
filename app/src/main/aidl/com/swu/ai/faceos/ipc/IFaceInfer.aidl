// FaceOS 跨进程推理接口（Binder / AIDL）
//
// 【操作系统视角 · 进程与 IPC】
//   主进程 :main  负责 CameraX 采集、预处理、UI 渲染
//   AI 进程 :ai   只负责 ONNX Runtime 推理，崩溃/GC 抖动不拖累 UI
//   两者通过 Binder 驱动通信，一次 detect() = 一次 Binder 事务（数据拷贝经内核缓冲区）
//
// 数据契约（刻意做成"小而整"的数组，避免 Parcelable 开销）：
//   入参 chwRgb      —— 已 letterbox 到 inputSize×inputSize 的 CHW 三平面字节，长度 3*S*S
//   返回值           —— 定长扁平数组：
//                       [0] 服务端推理耗时 ms
//                       [1] 人脸个数 n
//                       之后每张脸 15 个 float：x1,y1,x2,y2,score, 5 个关键点(x,y)
//                       坐标为"模型输入空间"（0..S），由调用方按 letterbox 比例还原

package com.swu.ai.faceos.ipc;

interface IFaceInfer {
    float[] detect(in byte[] chwRgb, int inputSize);

    /** 服务所在进程的 PID，用于在调试页证明"真的跑在另一个进程里" */
    int servicePid();

    /** 模型加载耗时（ms），0 表示尚未加载 */
    long modelLoadMs();
}
