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
import java.util.concurrent.atomic.AtomicInteger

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

    /** 最近一次故障原因（断连 / 超时 / 模型加载失败 / 序列化失败），正常时为 null */
    val lastError: String?
        get() = null

    /**
     * IPC 通道的运行时快照（多行文本，直接贴到调试页）：
     * 绑定状态、远端 PID、请求次数、失败/超时次数、重连次数、最近一次事务的编号与收发时间。
     * 单进程模式没有 Binder 事务，返回一句说明即可。
     */
    fun ipcSnapshot(): String = ""

    /** 故障注入：让 :ai 进程自杀（单进程模式无操作）。默认空实现，只有双进程有意义。 */
    fun crashForTest() {}
}

/** 双进程：Binder 调 :ai 进程的 FaceInferService，并要求断连后自动重连。 */
class RemoteEngine(
    private val context: Context,
    private val cfg: EngineConfig,
    /**
     * 在途帧闸门由调用方（相机流水线）注入并持有：
     * 限流必须发生在"帧进入流水线"的那一刻，而不是等进了 detect() 才拦。
     * 否则相机线程已经把整帧像素搬了一遍，再丢掉等于白做一次 4.9MB 拷贝。
     */
    private val gate: FrameGate = FrameGate(0),
) : IInferEngine {

    override val modeName = "双进程(Binder·:ai)"
    override val isRemote = true

    /** 后端由 :ai 进程上报；服务还没加载完模型时如实显示"未加载" */
    override val provider: String
        get() = runCatching { proxy?.provider() ?: "未加载" }.getOrDefault("未加载")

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
    override var lastError: String? = null
        private set

    // ───────────────────────── IPC 事务记录 ─────────────────────────
    // 要求："记录请求编号、发送/接收时间、进程 PID 和异常状态"。
    // 每个 Binder 事务分配一个自增编号，记录发起时刻、返回时刻、耗时与结果状态；
    // 计数器另存，便于调试页直接显示"请求多少次、失败多少次、超时多少次"。

    private val ipcSeq = AtomicInteger(0)
    private val ipcOk = AtomicInteger(0)
    private val ipcFail = AtomicInteger(0)
    private val ipcTimeout = AtomicInteger(0)

    /** 一次 Binder 事务的记录（时间均为墙上时钟，便于和 logcat/Perfetto 对齐） */
    private data class IpcRec(
        val seq: Int,
        val sendWall: Long,
        val recvWall: Long,
        val durMs: Long,
        val pid: Int,
        val status: String,
    )

    private val lastRec = java.util.concurrent.atomic.AtomicReference<IpcRec?>(null)

    /** 当前在途事务的起始时刻（ns），0 表示没有在途事务 —— 看门狗据此判断超时 */
    private val callStartNs = java.util.concurrent.atomic.AtomicLong(0L)
    private val timeoutFlagged = java.util.concurrent.atomic.AtomicBoolean(false)
    private val watchdogHandler = Handler(Looper.getMainLooper())
    private val watchdog = object : Runnable {
        override fun run() {
            val start = callStartNs.get()
            if (start != 0L) {
                val el = (SystemClock.elapsedRealtimeNanos() - start) / 1_000_000
                if (el > IPC_TIMEOUT_MS && timeoutFlagged.compareAndSet(false, true)) {
                    ipcTimeout.incrementAndGet()
                    lastError = "IPC 超时 ${el}ms（:ai 未在 ${IPC_TIMEOUT_MS}ms 内返回）"
                    Log.e(TAG, "IPC 事务超时：已在途 ${el}ms，远端 pid=$enginePid")
                }
            }
            watchdogHandler.postDelayed(this, 200L)
        }
    }

    /** 已自动重连次数（答辩时可以直接展示"杀掉服务进程后自愈"） */
    @Volatile
    var reconnectCount: Int = 0
        private set

    private var stopped = false
    private var bound = false
    /** 连续失败次数：只用于退避与止损，成功后清零（reconnectCount 是累计值，给日志取证用） */
    private var failStreak = 0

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
            failStreak = 0
            Log.i(TAG, "已绑定 :ai 推理进程 pid=$enginePid 配置=${cfg.tag()}（第 $reconnectCount 次重连）")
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
        failStreak++
        if (failStreak > MAX_RECONNECT) {
            lastError = "连续 $MAX_RECONNECT 次重连失败，检查 :ai 进程是否被系统限制"
            Log.e(TAG, lastError!!)
            return
        }
        // 退避：首次 300ms，之后逐步拉长到 3s，避免绑定不上时每 300ms 空转
        val delayMs = (300L * failStreak).coerceAtMost(3_000L)
        main.postDelayed({
            if (stopped) return@postDelayed
            runCatching { context.unbindService(connection) }
            bound = false
            start()
        }, delayMs)
    }

    override fun start() {
        if (stopped) return
        // 看门狗只在双进程模式下有意义：同步 Binder 调用卡住时，主线程无法感知，
        // 这里每 200ms 检查一次在途事务是否已超过 IPC_TIMEOUT_MS
        watchdogHandler.removeCallbacks(watchdog)
        watchdogHandler.postDelayed(watchdog, 200L)
        if (bound) return
        val intent = Intent(context, FaceInferService::class.java)
        val ok = runCatching {
            context.bindService(intent, connection, Context.BIND_AUTO_CREATE)
        }.onFailure {
            lastError = "绑定失败：${it.message}"
            Log.e(TAG, "bindService 异常", it)
        }.getOrDefault(false)
        bound = ok
        if (!ok) {
            // bindService 返回 false 时系统不会回调 onServiceDisconnected，
            // 以前这里就静静卡死，界面永远停在"正在重连"却再也不重试。
            lastError = "绑定 :ai 推理服务失败（bindService 返回 false）"
            Log.w(TAG, "bindService 返回 false，安排第 $reconnectCount 次重试")
            scheduleReconnect()
        }
    }

    override fun release() {
        stopped = true
        watchdogHandler.removeCallbacks(watchdog)
        if (bound) runCatching { context.unbindService(connection) }
        proxy = null
        ready = false
        worker.shutdown()
    }

    /**
     * 所有 Binder 事务的统一入口：编号 → 记发送时刻 → 调用 → 记接收时刻/结果。
     * 成功/异常都要留下记录，超时由看门狗另行计数（同步调用无法中断，只能事后暴露）。
     */
    private fun <T> ipcWrap(section: String, empty: T, body: () -> T): T {
        if (proxy == null) {
            ipcFail.incrementAndGet()
            lastError = "推理服务未就绪"
            return empty
        }
        val seq = ipcSeq.incrementAndGet()
        val sendWall = System.currentTimeMillis()
        val t0 = SystemClock.elapsedRealtimeNanos()
        callStartNs.set(t0)
        timeoutFlagged.set(false)
        var status = "OK"
        try {
            Trace.beginSection(section)
            return try {
                body()
            } finally {
                Trace.endSection()
            }
        } catch (t: Throwable) {
            status = "ERR " + t.javaClass.simpleName
            ipcFail.incrementAndGet()
            lastError = "调用失败：${t.javaClass.simpleName}"
            Log.e(TAG, "Binder 事务 #$seq 失败", t)
            return empty
        } finally {
            val recv = SystemClock.elapsedRealtimeNanos()
            callStartNs.set(0L)
            if (status == "OK") ipcOk.incrementAndGet()
            lastRec.set(
                IpcRec(seq, sendWall, System.currentTimeMillis(), (recv - t0) / 1_000_000, enginePid, status)
            )
        }
    }

    override fun detect(chw: ByteArray, inputSize: Int, scale: Float): InferReply =
        ipcWrap("FaceOS/binder-call", InferReply(emptyList(), 0f, 0f)) {
            val p = proxy!!
            val t0 = SystemClock.elapsedRealtimeNanos()
            val raw = p.detect(chw, inputSize)
            parse(raw, scale, (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000f)
        }

    override fun embed(chw: ByteArray, inputSize: Int): FloatArray =
        ipcWrap("FaceOS/binder-embed", FloatArray(512)) { proxy!!.embed(chw, inputSize) }

    override fun liveness(chw: ByteArray, inputSize: Int): FloatArray =
        ipcWrap("FaceOS/binder-liveness", FloatArray(3)) { proxy!!.liveness(chw, inputSize) }

    override fun ipcSnapshot(): String {
        val r = lastRec.get()
        val bound = if (proxy != null) "已连接 pid $enginePid" else "未连接"
        return buildString {
            append("IPC 通道 $bound · 请求 ${ipcSeq.get()} 次 · 成功 ${ipcOk.get()} · 失败 ${ipcFail.get()}")
            append(" · 超时 ${ipcTimeout.get()} · 重连 $reconnectCount")
            if (r != null) {
                append("\n最近 #${r.seq} →pid ${r.pid} ")
                append(fmtTime(r.sendWall)).append("→").append(fmtTime(r.recvWall))
                append(" ${r.durMs}ms ").append(r.status)
            }
            if (lastError != null) append("\n异常：$lastError")
        }
    }

    private fun fmtTime(ms: Long): String {
        val t = java.text.SimpleDateFormat("HH:mm:ss.SSS", java.util.Locale.US)
        return t.format(java.util.Date(ms))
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
        /** 连续重连上限：超过就停下并如实报错，不再空转 */
        private const val MAX_RECONNECT = 20
        /**
         * 单次 Binder 事务的超时判据。
         * 正常检测往返 40~90ms（含唤醒远端线程），给 10 倍余量：超过 1000ms 说明远端被挂住
         * （GC 停顿、会话重建、被系统冻结），必须计入超时并在调试页暴露，而不是让延迟统计里
         * 悄悄混进一个 3 秒的样本。
         */
        private const val IPC_TIMEOUT_MS = 1000L
    }
}

/** 单进程：本进程内直接持有三个 ORT 会话，不做任何跨进程调用。 */
class LocalEngine(
    private val context: Context,
    private val cfg: EngineConfig,
    /** 与双进程一致：闸门由相机流水线注入，限流点在"帧进入流水线"处 */
    private val gate: FrameGate = FrameGate(0),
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
        // 模型加载失败要在界面上说清楚"哪个模型没起来"，而不是永远显示"模型加载中"
        lastError = when {
            det == null -> "检测模型加载失败（assets/models 缺失或算子不支持）"
            rec == null -> "识别模型加载失败"
            live == null -> "活体模型加载失败"
            else -> null
        }
        Log.i("LocalEngine", "单进程引擎就绪，三模型加载 ${modelLoadMs}ms，后端=${provider}")
    }

    @Volatile
    override var lastError: String? = null
        private set

    override fun ipcSnapshot(): String =
        "单进程：推理在本进程内直调，无 Binder 事务（对照组的成本就在这里省掉了）"

    override fun release() {
        det?.close(); rec?.close(); live?.close()
        det = null; rec = null; live = null
        ready = false
    }

    override fun detect(chw: ByteArray, inputSize: Int, scale: Float): InferReply {
        val d = det ?: return InferReply(emptyList(), 0f, 0f)
        val t0 = SystemClock.elapsedRealtimeNanos()
        Trace.beginSection("FaceOS/local-infer")
        return try {
            val faces = runCatching { d.detectChw(chw, scale) }.getOrElse {
                Log.e("LocalEngine", "本地检测失败", it); emptyList()
            }
            val ms = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000f
            InferReply(faces, ms, ms) // 单进程没有 IPC，服务端耗时≈端到端耗时
        } finally {
            // 区间只在 finally 收口一次：begin 之后任何异常路径都不会漏掉 end
            Trace.endSection()
        }
    }

    override fun embed(chw: ByteArray, inputSize: Int): FloatArray =
        rec?.let { runCatching { it.embed(chw) }.getOrNull() } ?: FloatArray(512)

    override fun liveness(chw: ByteArray, inputSize: Int): FloatArray =
        live?.let { runCatching { it.scores(chw) }.getOrNull() } ?: FloatArray(3)

    override fun droppedCount(): Int = gate.droppedCount()
    override fun availablePermits(): Int = gate.availablePermits()
}
