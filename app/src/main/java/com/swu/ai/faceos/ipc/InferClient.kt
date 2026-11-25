package com.swu.ai.faceos.ipc

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import android.os.SystemClock
import android.os.Trace
import android.util.Log
import com.swu.ai.faceos.infer.DetectedFace
import com.swu.ai.faceos.infer.PreparedFrame
import com.swu.ai.faceos.schedule.FrameGate
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

/** 一次跨进程推理的返回：人脸框（已还原到源图坐标）+ 两段耗时 */
data class InferReply(
    val faces: List<DetectedFace>,
    /** 服务端自己统计的推理耗时（不含跨进程开销） */
    val serviceMs: Float,
    /** 主进程看到的端到端耗时（预处理 + Binder 往返 + 推理） */
    val roundTripMs: Float,
)

/**
 * 主进程侧的推理客户端：绑定 :ai 进程的 FaceInferService，并按帧提交任务。
 *
 * 【操作系统视角】
 *   - bindService → Binder 驱动建立跨进程引用，拿到 IFaceInfer 代理对象
 *   - FrameGate(Semaphore) 约束"在途请求数"，算不完就丢帧而不是排队堆积（防止内存暴涨与延迟雪崩）
 *   - 单线程执行器串行提交：Binder 调用是同步阻塞的，并发提交只会让 Binder 线程池抢锁
 */
class InferClient(
    private val context: Context,
    private val maxInFlight: Int = 1,
) {

    private val gate = FrameGate(maxInFlight)
    private val worker = Executors.newSingleThreadExecutor { r ->
        Thread(r, "infer-ipc").apply { priority = Thread.NORM_PRIORITY + 1 }
    }

    @Volatile
    private var proxy: IFaceInfer? = null

    /** 远端进程 pid（绑定成功后才有值） */
    @Volatile
    var remotePid: Int = 0
        private set

    @Volatile
    var modelLoadMs: Long = 0L
        private set

    @Volatile
    var isBound: Boolean = false
        private set

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            proxy = IFaceInfer.Stub.asInterface(service)
            isBound = proxy != null
            runCatching {
                remotePid = proxy?.servicePid() ?: 0
                modelLoadMs = proxy?.modelLoadMs() ?: 0L
            }.onFailure { Log.w(TAG, "读取服务信息失败", it) }
            Log.i(TAG, "已绑定 :ai 推理进程 pid=$remotePid")
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            proxy = null
            isBound = false
            Log.w(TAG, "与 :ai 推理进程断开")
        }
    }

    fun bind() {
        val intent = Intent(context, FaceInferService::class.java)
        context.bindService(intent, connection, Context.BIND_AUTO_CREATE)
    }

    fun unbind() {
        if (isBound || proxy != null) runCatching { context.unbindService(connection) }
        proxy = null
        isBound = false
        worker.shutdown()
    }

    /**
     * 提交一帧（非阻塞）。拿不到许可说明上一帧还在算 → 直接丢弃并计数。
     * @param onResult 回调在执行器线程上触发，调用方需自行切主线程
     */
    fun submit(frame: PreparedFrame, inputSize: Int, onResult: (InferReply) -> Unit) {
        val p = proxy
        if (p == null) return
        if (!gate.tryEnter()) {
            gate.onDrop()
            return
        }
        worker.execute {
            val t0 = SystemClock.elapsedRealtimeNanos()
            try {
                Trace.beginSection("FaceOS/binder-call")
                val raw = p.detect(frame.chw, inputSize)
                Trace.endSection()
                val roundTrip = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000f
                onResult(parse(raw, frame.scale, roundTrip))
            } catch (t: Throwable) {
                Log.e(TAG, "Binder 调用失败", t)
            } finally {
                gate.exit()
            }
        }
    }

    /**
     * 同步检测（在调用线程上阻塞 Binder）。用于"检测→对齐→识别"这种必须按顺序走的流程：
     * 异步回调会把 bitmap 的生命周期搞乱，这里宁可直接等。
     */
    fun detectSync(frame: PreparedFrame, inputSize: Int): InferReply {
        val p = proxy ?: return InferReply(emptyList(), 0f, 0f)
        if (!gate.tryEnter()) {
            gate.onDrop()
            return InferReply(emptyList(), 0f, 0f)
        }
        val t0 = SystemClock.elapsedRealtimeNanos()
        return try {
            Trace.beginSection("FaceOS/binder-call")
            val raw = p.detect(frame.chw, inputSize)
            Trace.endSection()
            parse(raw, frame.scale, (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000f)
        } catch (t: Throwable) {
            Log.e(TAG, "Binder 检测失败", t)
            InferReply(emptyList(), 0f, 0f)
        } finally {
            gate.exit()
        }
    }

    /** 同步识别：返回 512 维嵌入（未归一化） */
    fun embedSync(chw: ByteArray, inputSize: Int): FloatArray {
        val p = proxy ?: return FloatArray(512)
        return try {
            Trace.beginSection("FaceOS/binder-embed")
            p.embed(chw, inputSize)
        } catch (t: Throwable) {
            Log.e(TAG, "Binder 识别失败", t)
            FloatArray(512)
        } finally {
            Trace.endSection()
        }
    }

    /** 同步活体：返回 3 类概率 */
    fun livenessSync(chw: ByteArray, inputSize: Int): FloatArray {
        val p = proxy ?: return FloatArray(3)
        return try {
            Trace.beginSection("FaceOS/binder-liveness")
            p.liveness(chw, inputSize)
        } catch (t: Throwable) {
            Log.e(TAG, "Binder 活体失败", t)
            FloatArray(3)
        } finally {
            Trace.endSection()
        }
    }

    fun droppedCount(): Int = gate.droppedCount()

    fun availablePermits(): Int = gate.availablePermits()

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
        private const val TAG = "InferClient"
    }
}
