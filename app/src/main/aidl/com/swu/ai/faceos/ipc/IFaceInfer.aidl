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

    /**
     * 下发本次运行的推理配置（EngineConfig.tag() 串，如 "int8_t4_cpu_2proc_q1_det640"）。
     *
     * 为什么必须显式传而不是让服务自己读 SharedPreferences：
     * SharedPreferences 是"进程内缓存 + 文件"的模型，跨进程不做同步。
     * 主进程 save() 之后 :ai 进程读到的可能还是旧值（apply() 异步落盘 + 各自内存副本），
     * 实测表现为：切到 det640 后 :ai 仍用 320 的检测会话，长度校验直接判非法并返回空结果 —— 画面里明明有脸却检测 0 张。
     * 因此配置由主进程作为唯一来源，绑定成功后经 Binder 下发，服务端据此重建会话。
     */
    void configure(String cfg);

    /**
     * 故障注入：让 :ai 进程立刻自杀。
     *
     * 为什么需要单独开一个接口而不是 adb shell kill：
     * 非 root 的 shell 用户对 app 进程没有信号权限（实测 `kill: Operation not permitted`），
     * 只有同 UID 的进程能互相发信号。所以由服务自己执行 killProcess(myPid)，
     * 精确模拟"推理进程被系统低内存杀手干掉"这一幕，用来验证主进程的断连检测与自动重连。
     */
    void crashForTest();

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
