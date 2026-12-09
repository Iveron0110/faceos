package com.swu.ai.faceos.ipc

import android.app.Service
import android.content.Intent
import android.os.IBinder
import android.os.Process
import android.os.SystemClock
import android.os.Trace
import android.util.Log
import com.swu.ai.faceos.infer.DetectedFace
import com.swu.ai.faceos.infer.FaceDetector
import com.swu.ai.faceos.infer.FaceLiveness
import com.swu.ai.faceos.infer.EngineConfig
import com.swu.ai.faceos.infer.EngineSettings
import com.swu.ai.faceos.infer.FaceRecognizer
import com.swu.ai.faceos.infer.InferConfig
import java.util.concurrent.locks.ReentrantReadWriteLock

/**
 * 独立进程内的人脸推理服务（android:process=":ai"）。
 *
 * 【操作系统机制落点】
 *   1. 进程管理：本 Service 跑在 :ai 进程，与 :main 完全隔离的地址空间；
 *      UI 进程被 GC/后台限制/Activity 重建都不影响推理会话。
 *   2. 常驻会话：ONNX Runtime 会话在 onCreate 里只建一次，跨多帧复用，
 *      避免每帧重新 JIT/建图（实测冷启动 ~百 ms 级）。
 *   3. 线程调度：本进程内只有推理线程（Binder 线程池 + 1 个计算线程），
 *      不会和 RenderThread 抢同一组大核。
 *   4. Binder IPC：detect() 由主进程同步调用，数据走一次内核拷贝。
 */
class FaceInferService : Service() {

    /**
     * 本次运行的推理配置。**只能由主进程通过 [IFaceInfer.configure] 下发**，
     * 不能在本进程读 SharedPreferences —— 跨进程缓存不同步，会导致"主进程切了配置、服务端还在用旧的"。
     * 初始值只作为 configure 到来之前的兜底。
     */
    @Volatile
    private var cfg = EngineConfig()

    @Volatile
    private var detSizeInUse = 0

    private var detector: FaceDetector? = null
    private var recognizer: FaceRecognizer? = null
    private var liveness: FaceLiveness? = null
    private var loadMs: Long = 0L

    /**
     * 会话生命周期用读写锁保护。
     *
     * 场景：Binder 线程池里可能同时有 4 个 detect() 在跑（q4），此时主进程下发 configure()
     * 会 close 掉这三个会话。ORT 的 OrtSession.close() 不是"等当前 Run 结束"，而是直接释放
     * native 资源 —— 正在跑的推理会拿到野指针。这类崩溃在 demo 里是致命的，而且难复现。
     * 所以：推理持读锁（可并发），configure/onDestroy 持写锁（独占，等所有推理退出后才动手）。
     */
    private val rw = ReentrantReadWriteLock()
    private val readLock = rw.readLock()
    private val writeLock = rw.writeLock()

    private val stub = object : IFaceInfer.Stub() {

        override fun configure(cfg: String) {
            val parsed = EngineSettings.parse(cfg)
            writeLock.lock()
            try {
                val changed = parsed != this@FaceInferService.cfg
                this@FaceInferService.cfg = parsed
                Log.i(TAG, "收到配置 $cfg (changed=$changed) pid=${Process.myPid()}")
                // 配置变了就丢掉旧会话，下次请求按新配置重建；否则等于白改
                if (changed) {
                    runCatching { detector?.close(); recognizer?.close(); liveness?.close() }
                    detector = null
                    recognizer = null
                    liveness = null
                    detSizeInUse = 0
                    // 仍然用具名线程预热：Linux 的线程名由创建者继承，
                    // 若在 Binder 线程里建模，ORT 的 worker 全叫 binder:xxx_n，调试页里就分不清是谁在算
                    Thread({
                        Process.setThreadPriority(Process.THREAD_PRIORITY_DISPLAY)
                        ensureDetector(parsed.detInputSize)
                    }, "infer-warmup").start()
                }
            } finally {
                writeLock.unlock()
            }
        }

        override fun detect(chwRgb: ByteArray, inputSize: Int): FloatArray {
            val t0 = SystemClock.elapsedRealtimeNanos()
            readLock.lock()
            Trace.beginSection("FaceOS/infer-service")
            try {
                // 数据完整性自检放在建模之前：长度对不上就是调用方和服务端尺寸不一致，
                // 早点报出来比"悄悄返回 0 张脸"好排查得多
                if (chwRgb.size != 3 * inputSize * inputSize) {
                    Log.w(TAG, "帧长度异常 size=${chwRgb.size} expect=${3 * inputSize * inputSize} detSizeInUse=$detSizeInUse")
                    return floatArrayOf(0f, 0f)
                }
                val det = ensureDetector(inputSize) ?: return floatArrayOf(0f, 0f)

                val faces = runCatching { det.detectChw(chwRgb, scale = 1.0f) }
                    .getOrElse {
                        Log.e(TAG, "推理失败", it)
                        emptyList()
                    }

                val svcMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000f
                return pack(svcMs, faces)
            } finally {
                Trace.endSection()
                readLock.unlock()
            }
        }

        override fun embed(chwRgb: ByteArray, inputSize: Int): FloatArray {
            readLock.lock()
            Trace.beginSection("FaceOS/infer-embed")
            try {
                val rec = ensureRecognizer() ?: return FloatArray(512)
                return runCatching { rec.embed(chwRgb) }.getOrElse {
                    Log.e(TAG, "识别失败", it)
                    FloatArray(512)
                }
            } finally {
                Trace.endSection()
                readLock.unlock()
            }
        }

        override fun liveness(chwRgb: ByteArray, inputSize: Int): FloatArray {
            readLock.lock()
            Trace.beginSection("FaceOS/infer-liveness")
            try {
                val live = ensureLiveness() ?: return FloatArray(3)
                return runCatching { live.scores(chwRgb) }.getOrElse {
                    Log.e(TAG, "活体失败", it)
                    FloatArray(3)
                }
            } finally {
                Trace.endSection()
                readLock.unlock()
            }
        }

        override fun crashForTest() {
            Log.i(TAG, "故障注入：模拟 :ai 进程被低内存杀手回收 pid=${Process.myPid()}")
            Process.killProcess(Process.myPid())
        }

        override fun servicePid(): Int = Process.myPid()

        override fun modelLoadMs(): Long = loadMs

        override fun provider(): String = detector?.actualProvider ?: "未加载"
    }

    override fun onCreate() {
        super.onCreate()
        Log.i(TAG, "推理服务启动 pid=${Process.myPid()} tid=${Process.myTid()}")
        // 注意：这里**不再**预热建模。模型尺寸/量化档位要等主进程 configure() 下发后才能定，
        // 提前按默认值建会话，一旦配置不同就得推倒重建，白付一次冷启动代价。
    }

    override fun onBind(intent: Intent?): IBinder {
        Log.i(TAG, "onBind 被主进程调用 pid=${Process.myPid()}")
        return stub
    }

    /**
     * 按调用方声明的尺寸建/取检测会话。
     * 会话尺寸以"本次请求的 inputSize"为准而不是配置里的默认值：
     * 这样即使 configure 因为绑定顺序晚到一步，也不会出现"传 640 的帧、用 320 的会话"这种错配。
     */
    @Synchronized
    private fun ensureDetector(size: Int = cfg.detInputSize): FaceDetector? {
        detector?.let { if (detSizeInUse == size) return it }
        runCatching { detector?.close() }
        detector = null
        return runCatching {
            FaceDetector(this, size, cfg).also {
                detector = it
                detSizeInUse = size
                loadMs = it.loadMs
                Log.i(TAG, "SCRFD 会话就绪 size=$size 后端=${it.actualProvider} 加载 ${it.loadMs}ms pid=${Process.myPid()}")
            }
        }.getOrElse {
            Log.e(TAG, "模型加载失败 size=$size", it)
            null
        }
    }

    @Synchronized
    private fun ensureRecognizer(): FaceRecognizer? {
        recognizer?.let { return it }
        return runCatching {
            FaceRecognizer(this, InferConfig.REC_INPUT_SIZE, cfg).also {
                recognizer = it
                Log.i(TAG, "EdgeFace 会话就绪，加载 ${it.loadMs}ms")
            }
        }.getOrElse {
            Log.e(TAG, "EdgeFace 加载失败", it)
            null
        }
    }

    @Synchronized
    private fun ensureLiveness(): FaceLiveness? {
        liveness?.let { return it }
        return runCatching {
            FaceLiveness(this, InferConfig.LIVENESS_INPUT_SIZE, cfg).also {
                liveness = it
                Log.i(TAG, "MiniFASNet 会话就绪，加载 ${it.loadMs}ms")
            }
        }.getOrElse {
            Log.e(TAG, "MiniFASNet 加载失败", it)
            null
        }
    }

    override fun onDestroy() {
        detector?.close()
        recognizer?.close()
        liveness?.close()
        detector = null
        recognizer = null
        liveness = null
        Log.i(TAG, "推理服务销毁 pid=${Process.myPid()}")
        super.onDestroy()
    }

    /** [0]=服务端耗时ms [1]=人脸数，其后每张脸 15 个 float */
    private fun pack(svcMs: Float, faces: List<DetectedFace>): FloatArray {
        val out = FloatArray(2 + faces.size * 15)
        out[0] = svcMs
        out[1] = faces.size.toFloat()
        var i = 2
        for (f in faces) {
            out[i++] = f.x1
            out[i++] = f.y1
            out[i++] = f.x2
            out[i++] = f.y2
            out[i++] = f.score
            for (k in 0 until 10) out[i++] = f.landmarks[k]
        }
        return out
    }

    companion object {
        private const val TAG = "FaceInferService"
    }
}
