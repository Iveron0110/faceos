package com.swu.ai.faceos.ipc

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import android.os.Trace
import android.util.Log
import com.swu.ai.faceos.infer.DetectedFace
import com.swu.ai.faceos.infer.EngineConfig
import com.swu.ai.faceos.infer.FaceDetector
import com.swu.ai.faceos.infer.FaceLiveness
import com.swu.ai.faceos.infer.FaceRecognizer
import com.swu.ai.faceos.infer.InferConfig
import com.swu.ai.faceos.infer.PreparedFrame
import com.swu.ai.faceos.schedule.FrameGate
import java.util.concurrent.Executors

/**
 * 推理引擎的统一抽象。
 *
 * 同一份 UI 代码可以跑在两种部署形态上：
 *   - [RemoteEngine]：bind :ai 独立进程，走 Binder（双进程，隔离好、IPC 有成本）
 *   - [LocalEngine] ：在本进程里直接持有 ORT 会话（单进程，省一次拷贝，但和 UI 抢 CPU）
 * 这两者构成"进程与 IPC"对照实验的两个配置，指标是 IPC 时延、端到端时延、内存、故障隔离。
 */
interface IInferEngine {
    val modeName: String
    val ready: Boolean
    val isRemote: Boolean
    /** 远端进程 pid；单进程模式下就是自己 */
    val enginePid: Int
    val modelLoadMs: Long
    /** 实际执行后端：CPU / NNAPI */
    val provider: String

    fun start()
    fun release()

    fun detect(chw: ByteArray, inputSize: Int, scale: Float = 1f): InferReply
    fun embed(chw: ByteArray, inputSize: Int): FloatArray
    fun liveness(chw: ByteArray, inputSize: Int): FloatArray

    fun droppedCount(): Int
    fun availablePermits(): Int

    /** 故障注入：让 :ai 进程自杀（单进程模式无操作）。默认空实现，只有双进程有意义。 */
    fun crashForTest() {}
}

/** 双进程：Binder 调 :ai 进程的 FaceInferService，并要求断连后自动重连。 */
class RemoteEngine(
    private val context: Context,
    private val cfg: EngineConfig,
) : IInferEngine {

    override val modeName = "双进程(Binder·:ai)"
    override val isRemote = true

    /** 后端由 :ai 进程上报；服务还没加载完模型时如实显示"未加载" */
    override val provider: String
        get() = runCatching { proxy?.provider() ?: "未加载" }.getOrDefault("未加载")

    private val gate = FrameGate(cfg.inFlight)
    private val worker = Executors.newSingleThreadExecutor { r ->
        Thread(r, "infer-ipc").apply { priority = Thread.NORM_PRIORITY + 1 }
    }
    private val main = Handler(Looper.getMainLooper())

    @Volatile
    private var proxy: IFaceInfer? = null

    @Volatile
    override var ready: Boolean = false
        private set

    @Volatile
    override var enginePid: Int = 0
        private set

    /**
     * 模型加载耗时必须是"现查"而不是 bind 时缓存：
     * 服务端是懒加载（第一次请求才建会话），bind 那一刻它还是 0。
     * 之前缓存成字段导致 CSV 里这一列永远是 0，等于丢掉了一个关键指标。
     */
    override val modelLoadMs: Long
        get() = runCatching { proxy?.modelLoadMs() ?: 0L }.getOrDefault(0L)

    /** 给 UI 看的最后一次故障原因（断连/超时/序列化失败） */
    @Volatile
    var lastError: String? = null
        private set

    /** 已自动重连次数（答辩时可以直接展示"杀掉服务进程后自愈"） */
    @Volatile
    var reconnectCount: Int = 0
        private set

    private var stopped = false
    private var bound = false

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            proxy = IFaceInfer.Stub.asInterface(service)
            ready = proxy != null
            runCatching {
                enginePid = proxy?.servicePid() ?: 0
                // 配置必须由主进程下发：两个进程各自读 SharedPreferences 会不同步，
                // 现象就是"界面已经切到 640，服务端还在用 320 的会话，直接判长度非法返回空"
                proxy?.configure(cfg.tag())
            }.onFailure { Log.w(TAG, "下发配置/读取服务信息失败", it) }
            lastError = null
            Log.i(TAG, "已绑定 :ai 推理进程 pid=$enginePid 配置=${cfg.tag()}（第 ${reconnectCount} 次重连）")
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            proxy = null
            ready = false
            lastError = "推理服务进程已断开"
            Log.w(TAG, "与 :ai 推理进程断开，准备重连")
            scheduleReconnect()
        }

        override fun onBindingDied(name: ComponentName?) {
            proxy = null
            ready = false
            lastError = "Binder 绑定失效"
            Log.w(TAG, "Binder 绑定失效，准备重连")
            scheduleReconnect()
        }

        override fun onNullBinding(name: ComponentName?) {
            proxy = null
            ready = false
            lastError = "推理服务返回空 Binder"
            Log.e(TAG, "onNullBinding")
        }
    }

    private fun scheduleReconnect() {
        if (stopped) return
        reconnectCount++
        main.postDelayed({
            if (stopped) return@postDelayed
            runCatching { context.unbindService(connection) }
            bound = false
            start()
        }, 300L)
    }

    override fun start() {
        if (bound || stopped) return
        val intent = Intent(context, FaceInferService::class.java)
        runCatching {
            bound = context.bindService(intent, connection, Context.BIND_AUTO_CREATE)
        }.onFailure {
            lastError = "绑定失败：${it.message}"
            Log.e(TAG, "bindService 失败", it)
        }
    }

    override fun release() {
        stopped = true
        if (bound) runCatching { context.unbindService(connection) }
        proxy = null
        ready = false
        worker.shutdown()
    }

    override fun detect(chw: ByteArray, inputSize: Int, scale: Float): InferReply {
        val p = proxy
        if (p == null) {
            lastError = "推理服务未就绪"
            return InferReply(emptyList(), 0f, 0f)
        }
        if (!gate.tryEnter()) {
            gate.onDrop()
            return InferReply(emptyList(), 0f, 0f)
        }
        val t0 = SystemClock.elapsedRealtimeNanos()
        return try {
            Trace.beginSection("FaceOS/binder-call")
            val raw = p.detect(chw, inputSize)
            Trace.endSection()
            parse(raw, scale, (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000f)
        } catch (t: Throwable) {
            lastError = "调用失败：${t.javaClass.simpleName}"
            Log.e(TAG, "Binder 检测失败", t)
            InferReply(emptyList(), 0f, 0f)
        } finally {
            gate.exit()
        }
    }

    override fun embed(chw: ByteArray, inputSize: Int): FloatArray {
        val p = proxy ?: return FloatArray(512)
        return try {
            Trace.beginSection("FaceOS/binder-embed")
            p.embed(chw, inputSize)
        } catch (t: Throwable) {
            lastError = "识别调用失败：${t.javaClass.simpleName}"
            Log.e(TAG, "Binder 识别失败", t)
            FloatArray(512)
        } finally {
            Trace.endSection()
        }
    }

    override fun liveness(chw: ByteArray, inputSize: Int): FloatArray {
        val p = proxy ?: return FloatArray(3)
        return try {
            Trace.beginSection("FaceOS/binder-liveness")
            p.liveness(chw, inputSize)
        } catch (t: Throwable) {
            lastError = "活体调用失败：${t.javaClass.simpleName}"
            Log.e(TAG, "Binder 活体失败", t)
            FloatArray(3)
        } finally {
            Trace.endSection()
        }
    }

    override fun droppedCount(): Int = gate.droppedCount()
    override fun availablePermits(): Int = gate.availablePermits()

    override fun crashForTest() {
        Log.i(TAG, "请求 :ai 进程注入崩溃 pid=$enginePid")
        runCatching { proxy?.crashForTest() }
    }

    private fun parse(raw: FloatArray?, scale: Float, roundTripMs: Float): InferReply {
        if (raw == null || raw.size < 2) return InferReply(emptyList(), 0f, roundTripMs)
        val svcMs = raw[0]
        val n = raw[1].toInt().coerceAtLeast(0)
        val faces = ArrayList<DetectedFace>(n)
        var i = 2
        repeat(n) {
            if (i + 15 > raw.size) return@repeat
            val lm = FloatArray(10) { raw[i + 5 + it] / scale }
            faces.add(
                DetectedFace(
                    x1 = raw[i] / scale,
                    y1 = raw[i + 1] / scale,
                    x2 = raw[i + 2] / scale,
                    y2 = raw[i + 3] / scale,
                    score = raw[i + 4],
                    landmarks = lm,
                )
            )
            i += 15
        }
        return InferReply(faces, svcMs, roundTripMs)
    }

    companion object {
        private const val TAG = "RemoteEngine"
    }
}

/** 单进程：本进程内直接持有三个 ORT 会话，不做任何跨进程调用。 */
class LocalEngine(
    private val context: Context,
    private val cfg: EngineConfig,
) : IInferEngine {

    override val modeName = "单进程(本地直调)"
    override val isRemote = false

    private var det: FaceDetector? = null
    private var rec: FaceRecognizer? = null
    private var live: FaceLiveness? = null

    @Volatile
    override var ready: Boolean = false
        private set

    override val enginePid: Int get() = android.os.Process.myPid()

    @Volatile
    override var modelLoadMs: Long = 0L
        private set

    override val provider: String
        get() = det?.actualProvider ?: "CPU"

    private val gate = FrameGate(cfg.inFlight)

    override fun start() {
        // 会话在调用线程上建立：单进程模式下这就是 UI 进程，冷启动会卡一下 ——
        // 这恰恰是对照实验要暴露的代价（双进程把这部分开销挪到了独立进程）
        val t0 = SystemClock.elapsedRealtime()
        det = runCatching { FaceDetector(context, cfg.detInputSize, cfg) }.getOrElse {
            Log.e("LocalEngine", "检测模型加载失败", it); null
        }
        rec = runCatching { FaceRecognizer(context, InferConfig.REC_INPUT_SIZE, cfg) }.getOrElse {
            Log.e("LocalEngine", "识别模型加载失败", it); null
        }
        live = runCatching { FaceLiveness(context, InferConfig.LIVENESS_INPUT_SIZE, cfg) }.getOrElse {
            Log.e("LocalEngine", "活体模型加载失败", it); null
        }
        modelLoadMs = SystemClock.elapsedRealtime() - t0
        ready = det != null
        Log.i("LocalEngine", "单进程引擎就绪，三模型加载 ${modelLoadMs}ms，后端=${provider}")
    }

    override fun release() {
        det?.close(); rec?.close(); live?.close()
        det = null; rec = null; live = null
        ready = false
    }

    override fun detect(chw: ByteArray, inputSize: Int, scale: Float): InferReply {
        val d = det ?: return InferReply(emptyList(), 0f, 0f)
        if (!gate.tryEnter()) {
            gate.onDrop()
            return InferReply(emptyList(), 0f, 0f)
        }
        val t0 = SystemClock.elapsedRealtimeNanos()
        return try {
            Trace.beginSection("FaceOS/local-infer")
            val faces = runCatching { d.detectChw(chw, scale) }.getOrElse {
                Log.e("LocalEngine", "本地检测失败", it); emptyList()
            }
            Trace.endSection()
            val ms = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000f
            InferReply(faces, ms, ms) // 单进程没有 IPC，服务端耗时≈端到端耗时
        } finally {
            gate.exit()
        }
    }

    override fun embed(chw: ByteArray, inputSize: Int): FloatArray =
        rec?.let { runCatching { it.embed(chw) }.getOrNull() } ?: FloatArray(512)

    override fun liveness(chw: ByteArray, inputSize: Int): FloatArray =
        live?.let { runCatching { it.scores(chw) }.getOrNull() } ?: FloatArray(3)

    override fun droppedCount(): Int = gate.droppedCount()
    override fun availablePermits(): Int = gate.availablePermits()
}
