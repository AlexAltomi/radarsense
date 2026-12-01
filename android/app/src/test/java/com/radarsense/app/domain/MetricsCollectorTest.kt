package com.radarsense.app.domain

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class MetricsCollectorTest {
    private fun MetricsCollector.addAll(latencies: Iterable<Int>) {
        for (latency in latencies) add(latency.toDouble(), fired = false, nowNanos = 0L)
    }

    @Test
    fun percentilesAreNearestRank() {
        val collector = MetricsCollector()
        collector.addAll((1..20).reversed())

        val summary = collector.flush()!!

        assertEquals(10.0, summary.latencyP50Ms, 0.0)
        assertEquals(19.0, summary.latencyP95Ms, 0.0)
        assertEquals(20, summary.predictions)
    }

    @Test
    fun countsFires() {
        val collector = MetricsCollector()
        collector.add(1.0, fired = true, nowNanos = 0L)
        collector.add(1.0, fired = false, nowNanos = 0L)
        collector.add(1.0, fired = true, nowNanos = 0L)

        assertEquals(2, collector.flush()!!.gestures)
    }

    @Test
    fun aFullBatchIsReturnedAndANewOneStarts() {
        val collector = MetricsCollector(capacity = 3)
        assertNull(collector.add(100.0, fired = true, nowNanos = 0L))
        assertNull(collector.add(200.0, fired = false, nowNanos = 0L))

        assertEquals(MetricsSummary(200.0, 300.0, 3, 1), collector.add(300.0, fired = false, nowNanos = 0L))

        assertNull(collector.add(5.0, fired = false, nowNanos = 0L))
        assertEquals("nothing of the first batch is left", MetricsSummary(5.0, 5.0, 1, 0), collector.flush())
    }

    @Test
    fun theIntervalClosesABatch() {
        val collector = MetricsCollector(intervalNanos = 100L)
        // The interval starts at the first sample of the batch, so a clock that starts high changes nothing.
        assertNull(collector.add(1.0, fired = false, nowNanos = 5_000L))
        assertNull(collector.add(1.0, fired = false, nowNanos = 5_099L))
        assertEquals(3, collector.add(1.0, fired = false, nowNanos = 5_100L)!!.predictions)

        assertNull(collector.add(1.0, fired = false, nowNanos = 5_150L))
        assertNull(collector.add(1.0, fired = false, nowNanos = 5_249L))
        assertEquals(3, collector.add(1.0, fired = false, nowNanos = 5_250L)!!.predictions)
    }

    @Test
    fun emptyFlushIsNull() {
        assertNull(MetricsCollector().flush())
    }

    @Test
    fun negativeLatencyBecomesZero() {
        val collector = MetricsCollector()
        collector.add(-3.0, fired = false, nowNanos = 0L)

        assertEquals(0.0, collector.flush()!!.latencyP50Ms, 0.0)
    }

    @Test
    fun longLatencyIsCappedAt60000() {
        val collector = MetricsCollector()
        collector.add(90_000.0, fired = false, nowNanos = 0L)

        assertEquals(60_000.0, collector.flush()!!.latencyP95Ms, 0.0)
    }
}
