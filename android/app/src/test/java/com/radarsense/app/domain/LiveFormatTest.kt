package com.radarsense.app.domain

import org.junit.Assert.assertEquals
import org.junit.Test

class LiveFormatTest {
    private val mapping = ActionDispatcher.DEFAULT_MAPPING

    @Test
    fun aGestureIsNamedByItsCommandAndTheDashMeansNothingYet() {
        assertEquals("Next slide", LiveFormat.command("label3", mapping))
        assertEquals("None yet", LiveFormat.command("-", mapping))
        assertEquals("No gesture", LiveFormat.command("none", mapping))
        assertEquals("label3", LiveFormat.command("label3", emptyMap()))
    }

    @Test
    fun firedDetailSaysHowFastItReactedAndNothingElse() {
        assertEquals("Reacted in 120 ms", LiveFormat.firedDetail("label3", 120.0))
        assertEquals("Reacted in 16 ms", LiveFormat.firedDetail("label6", 16.4))
        assertEquals("", LiveFormat.firedDetail("label3", null))
        assertEquals("Waiting for a gesture", LiveFormat.firedDetail("-", null))
    }

    @Test
    fun expectedTitleAndNoteSayWhatTheReplayHas() {
        assertEquals("Previous slide", LiveFormat.expectedTitle("label2", mapping))
        assertEquals("No gesture", LiveFormat.expectedTitle("none", mapping))
        assertEquals("Not known", LiveFormat.expectedTitle("unknown", mapping))
        assertEquals("Waiting", LiveFormat.expectedTitle("-", mapping))
    }

    @Test
    fun theVerdictComparesOnlyWhenTheReplayHasAGesture() {
        assertEquals("Matches", LiveFormat.expectedNote("label3", "label3"))
        assertEquals("Differs", LiveFormat.expectedNote("label3", "label2"))
        assertEquals("Differs", LiveFormat.expectedNote("label3", "-"))
        assertEquals("Nothing to match", LiveFormat.expectedNote("none", "label3"))
        assertEquals("No label available", LiveFormat.expectedNote("unknown", "label3"))
        assertEquals("Start a stream", LiveFormat.expectedNote("-", "-"))
    }

    @Test
    fun predictionShowsTheCommandAndAWholePercent() {
        assertEquals("93%", LiveFormat.percent(0.934f))
        assertEquals("100%", LiveFormat.percent(1f))
        assertEquals("0%", LiveFormat.percent(0f))
        assertEquals("None yet", LiveFormat.command("-", mapping))
    }

    @Test
    fun windowsAreSummarisedInPlainWords() {
        assertEquals("12 windows checked · 3 skipped (busy)", LiveFormat.windows(12, 3))
        assertEquals("1 window checked · 0 skipped (busy)", LiveFormat.windows(1, 0))
    }

    @Test
    fun statusStartsWithACapital() {
        assertEquals("Streaming", LiveFormat.status("streaming"))
        assertEquals("Error: boom", LiveFormat.status("error: boom"))
    }

    @Test
    fun theAgeOfTheLastFireIsInPlainWords() {
        val fired = 100_000L
        assertEquals("", LiveFormat.firedAge(null, fired))
        assertEquals("Just now", LiveFormat.firedAge(fired, fired))
        assertEquals("Just now", LiveFormat.firedAge(fired, fired + 2_999))
        assertEquals("3 s ago", LiveFormat.firedAge(fired, fired + 3_000))
        assertEquals("59 s ago", LiveFormat.firedAge(fired, fired + 59_999))
        assertEquals("1 min ago", LiveFormat.firedAge(fired, fired + 60_000))
        assertEquals("2 min ago", LiveFormat.firedAge(fired, fired + 125_000))
    }

    @Test
    fun aClockThatMovedBackIsStillJustNow() {
        assertEquals("Just now", LiveFormat.firedAge(100_000L, 90_000L))
    }

    @Test
    fun aFireBecomesStaleAfterFiveSeconds() {
        assertEquals(false, LiveFormat.isStale(null, 1_000L))
        assertEquals(false, LiveFormat.isStale(1_000L, 5_999L))
        assertEquals(true, LiveFormat.isStale(1_000L, 6_000L))
    }
}
