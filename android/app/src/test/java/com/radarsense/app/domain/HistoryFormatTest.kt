package com.radarsense.app.domain

import java.time.ZoneId
import java.time.ZonedDateTime
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class HistoryFormatTest {
    private val utc = ZoneId.of("UTC")
    private val now = at(2026, 12, 2, 10, 0, 0)

    private fun at(y: Int, mo: Int, d: Int, h: Int, mi: Int, s: Int): Long =
        ZonedDateTime.of(y, mo, d, h, mi, s, 0, utc).toInstant().toEpochMilli()

    private fun record(gesture: String, expected: String = gesture, timeMs: Long = now, id: Long = 0) =
        GestureRecord(timeMs, gesture, 0.9f, 40.0, "test-model", expected, id)

    @Test
    fun aGestureIsShownAsTheCommandItTriggers() {
        val mapping = ActionDispatcher.DEFAULT_MAPPING
        assertEquals("Next slide", HistoryFormat.commandTitle("label3", mapping))
        assertEquals("Lights off", HistoryFormat.commandTitle("label6", mapping))
    }

    @Test
    fun aGestureWithNoActionKeepsItsOwnName() {
        assertEquals("label3", HistoryFormat.commandTitle("label3", emptyMap()))
    }

    @Test
    fun theTitleFollowsTheMappingThatIsInUse() {
        val changed = ActionDispatcher.DEFAULT_MAPPING + ("label3" to Action.LightsOn)
        assertEquals("Lights on", HistoryFormat.commandTitle("label3", changed))
    }

    @Test
    fun expectedIsExplainedInWords() {
        val mapping = ActionDispatcher.DEFAULT_MAPPING
        assertEquals("No gesture", HistoryFormat.expectedTitle("none", mapping))
        assertEquals("Not known", HistoryFormat.expectedTitle("unknown", mapping))
        assertEquals("Previous slide", HistoryFormat.expectedTitle("label2", mapping))
    }

    @Test
    fun aRecordIsUnexpectedOnlyWhenTheExpectedGestureDiffersAndIsKnown() {
        assertFalse(HistoryFormat.isUnexpected(record("label3", expected = "label3")))
        assertFalse(HistoryFormat.isUnexpected(record("label3", expected = "unknown")))
        assertTrue(HistoryFormat.isUnexpected(record("label3", expected = "none")))
        assertTrue(HistoryFormat.isUnexpected(record("label3", expected = "label2")))
    }

    @Test
    fun countsListEveryGestureInModelOrderIncludingZeros() {
        val records = listOf(record("label3"), record("label3"), record("label2"))
        val counts = HistoryFormat.counts(records, ActionDispatcher.DEFAULT_MAPPING)
        assertEquals(
            listOf(
                CommandCount("label1", "Play / pause", 0),
                CommandCount("label2", "Previous slide", 1),
                CommandCount("label3", "Next slide", 2),
                CommandCount("label6", "Lights off", 0),
                CommandCount("label7", "Lights on", 0),
            ),
            counts,
        )
    }

    @Test
    fun unexpectedCountIgnoresRecordsWithNoKnownExpectation() {
        val records = listOf(
            record("label3"),
            record("label3", expected = "none"),
            record("label2", expected = "label1"),
            record("label2", expected = "unknown"),
        )
        assertEquals(2, HistoryFormat.unexpectedCount(records))
    }

    @Test
    fun dayLabelsSayTodayYesterdayThenTheDate() {
        assertEquals("Today", HistoryFormat.dayLabel(at(2026, 12, 2, 0, 0, 1), now, utc))
        assertEquals("Yesterday", HistoryFormat.dayLabel(at(2026, 12, 1, 23, 59, 59), now, utc))
        assertEquals("30 Nov", HistoryFormat.dayLabel(at(2026, 11, 30, 12, 0, 0), now, utc))
        assertEquals("30 Nov 2025", HistoryFormat.dayLabel(at(2025, 11, 30, 12, 0, 0), now, utc))
    }

    @Test
    fun dayLabelsUseTheGivenTimeZone() {
        val bucharest = ZoneId.of("Europe/Bucharest")
        // 22:30 UTC on 1 Dec is already 2 Dec at 00:30 in Bucharest.
        assertEquals("Today", HistoryFormat.dayLabel(at(2026, 12, 1, 22, 30, 0), now, bucharest))
        assertEquals("Yesterday", HistoryFormat.dayLabel(at(2026, 12, 1, 22, 30, 0), now, utc))
    }

    @Test
    fun recordsAreGroupedByDayKeepingTheNewestFirstOrder() {
        val records = listOf(
            record("label3", timeMs = at(2026, 12, 2, 6, 59, 29), id = 3),
            record("label2", timeMs = at(2026, 12, 2, 6, 59, 23), id = 2),
            record("label1", timeMs = at(2026, 12, 1, 19, 29, 55), id = 1),
        )
        val groups = HistoryFormat.groupByDay(records, now, utc)
        assertEquals(listOf("Today", "Yesterday"), groups.map { it.label })
        assertEquals(listOf(listOf(3L, 2L), listOf(1L)), groups.map { g -> g.records.map { it.id } })
    }

    @Test
    fun valuesAreFormattedTheSameWayOnEveryPhone() {
        val t = at(2026, 12, 2, 6, 59, 29)
        assertEquals("06:59:29", HistoryFormat.clock(t, utc))
        assertEquals("2 Dec 2026, 06:59:29", HistoryFormat.fullDate(t, utc))
        assertEquals("0.99", HistoryFormat.confidence(0.994f))
        assertEquals("1.00", HistoryFormat.confidence(1.0f))
        assertEquals("15 ms", HistoryFormat.latency(15.4))
    }
}
