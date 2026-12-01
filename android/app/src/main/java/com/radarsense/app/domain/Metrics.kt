package com.radarsense.app.domain

import kotlin.math.ceil

/** One batch of classification metrics. A latency runs from the arrival of a window's last frame to its result. */
data class MetricsSummary(
    val latencyP50Ms: Double,
    val latencyP95Ms: Double,
    val predictions: Int,
    val gestures: Int,
)

/** A batch with what it was measured on. */
data class MetricsReport(val device: String, val modelVersion: String, val summary: MetricsSummary)

/** Where batches go. Sending may fail by throwing; the batch is then lost. */
fun interface MetricsSink {
    suspend fun send(report: MetricsReport)
}

object NoMetricsSink : MetricsSink {
    override suspend fun send(report: MetricsReport) = Unit
}

/** The device name in the form the server accepts: printable ASCII, 1 to 64 characters. */
fun deviceName(manufacturer: String?, model: String?): String =
    listOfNotNull(manufacturer, model)
        .joinToString(" ")
        .filter { it in ' '..'~' }
        .trim()
        .take(64)
        .ifEmpty { "unknown" }

/**
 * Collects the latency of every classified window and counts the fires. Not thread-safe: use it from one coroutine.
 * Adding a window allocates nothing, except the summary of the one that closes a batch.
 */
class MetricsCollector(
    capacity: Int = 512,
    private val intervalNanos: Long = 60_000_000_000L,
) {
    private val latencies = DoubleArray(capacity)
    private var count = 0
    private var fires = 0
    private var firstNanos = 0L

    /** Returns the batch when it is full, or when the interval since its first window has passed. */
    fun add(latencyMs: Double, fired: Boolean, nowNanos: Long): MetricsSummary? {
        if (count == 0) firstNanos = nowNanos
        latencies[count++] = latencyMs.coerceIn(0.0, MAX_LATENCY_MS) // the range the server accepts
        if (fired) fires++
        return if (count == latencies.size || nowNanos - firstNanos >= intervalNanos) flush() else null
    }

    /** Returns what has been collected and starts a new batch. Null if there is nothing. */
    fun flush(): MetricsSummary? {
        if (count == 0) return null
        latencies.sort(0, count) // the batch is over, so its order no longer matters
        val summary = MetricsSummary(nearestRank(0.50), nearestRank(0.95), count, fires)
        count = 0
        fires = 0
        return summary
    }

    /** Of the first [count] values, which must be sorted. */
    private fun nearestRank(p: Double) = latencies[ceil(p * count).toInt() - 1]

    private companion object {
        const val MAX_LATENCY_MS = 60_000.0
    }
}
