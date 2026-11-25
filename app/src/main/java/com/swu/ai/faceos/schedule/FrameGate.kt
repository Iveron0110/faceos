package com.swu.ai.faceos.schedule

import java.util.concurrent.Semaphore
import java.util.concurrent.atomic.AtomicInteger

/**
 * 帧级限流闸门：把"相机生产者"和"推理消费者"之间做成有界缓冲。
 *
 * 对应实验要求 §2.3：用 Semaphore 做在途任务数约束，并保证异常/超时路径也能释放许可。
 * 用法：
 *   if (gate.tryEnter()) { try { infer(frame) } finally { gate.exit() } } else { gate.onDrop() }
 */
class FrameGate(permits: Int = 1) {

    private val semaphore = Semaphore(permits, true)
    private val dropped = AtomicInteger(0)

    /** 尝试获取一次推理许可；拿不到说明上一帧还没算完，本帧应丢弃（保证响应性） */
    fun tryEnter(): Boolean = semaphore.tryAcquire()

    /** 必须在 finally 中调用，否则许可泄漏，界面会永久卡住 */
    fun exit() {
        semaphore.release()
    }

    /** 当前可用许可数（调试页展示项之一） */
    fun availablePermits(): Int = semaphore.availablePermits()

    /** 累计丢弃帧数（调试页展示项之一） */
    fun droppedCount(): Int = dropped.get()

    fun onDrop() {
        dropped.incrementAndGet()
    }
}
