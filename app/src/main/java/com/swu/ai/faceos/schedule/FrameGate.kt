package com.swu.ai.faceos.schedule

import java.util.concurrent.Semaphore
import java.util.concurrent.atomic.AtomicInteger

/**
 * 帧级限流闸门：把"相机生产者"和"推理消费者"之间做成有界缓冲。
 *
 * 对应实验要求 §2.3：用 Semaphore 做在途任务数约束，并保证异常/超时路径也能释放许可。
 * 用法：
 *   if (gate.tryEnter()) { try { infer(frame) } finally { gate.exit() } } else { gate.onDrop() }
 *
 * permits <= 0 表示**不限流**（无界提交），此时闸门退化成直通：
 * 一定不能写成 `Semaphore(0)` —— 那会一个许可都拿不到，所有帧被丢弃、界面完全不动，
 * 与"无界"的语义正好相反。这个分支用来做"有界 vs 无界"的背压对照。
 *
 * 【调试页要的三项以上动态状态】可用许可数、在途任务数、已进入流水线的帧数、累计丢帧数
 * —— 四个量都在这里计数，避免 UI 侧再各自维护一份而对不上。
 */
class FrameGate(permits: Int = 1) {

    private val unbounded = permits <= 0
    private val total = if (unbounded) -1 else permits
    private val semaphore = Semaphore(if (unbounded) 1 else permits, true)
    private val dropped = AtomicInteger(0)
    /** 成功进入流水线（拿到许可）的帧数 */
    private val accepted = AtomicInteger(0)
    /** 当前在途（已进入、尚未 exit）的帧数 */
    private val inFlight = AtomicInteger(0)

    /** 尝试获取一次推理许可；拿不到说明上一帧还没算完，本帧应丢弃（保证响应性） */
    fun tryEnter(): Boolean {
        if (unbounded) {
            accepted.incrementAndGet()
            inFlight.incrementAndGet()
            return true
        }
        if (!semaphore.tryAcquire()) return false
        accepted.incrementAndGet()
        inFlight.incrementAndGet()
        return true
    }

    /** 必须在 finally 中调用，否则许可泄漏，界面会永久卡住 */
    fun exit() {
        inFlight.decrementAndGet()
        if (!unbounded) semaphore.release()
    }

    /** 当前可用许可数（调试页展示项之一）；-1 表示不限流 */
    fun availablePermits(): Int = if (unbounded) -1 else semaphore.availablePermits()

    /** 许可总数；-1 表示不限流 */
    fun totalPermits(): Int = total

    /** 累计丢弃帧数（调试页展示项之一） */
    fun droppedCount(): Int = dropped.get()

    /** 已进入流水线的帧数（含已完成） */
    fun acceptedCount(): Int = accepted.get()

    /** 当前在途帧数 */
    fun inFlightCount(): Int = inFlight.get()

    fun onDrop() {
        dropped.incrementAndGet()
    }
}
