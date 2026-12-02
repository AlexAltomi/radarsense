package com.radarsense.app.ui.history

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import com.radarsense.app.domain.ActionDispatcher
import com.radarsense.app.domain.GestureRecord
import com.radarsense.app.ui.theme.RadarSenseTheme
import java.time.ZoneId
import java.time.ZonedDateTime
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test

class HistoryScreenTest {
    @get:Rule
    val rule = createComposeRule()

    private val utc = ZoneId.of("UTC")
    private fun at(d: Int, h: Int, mi: Int, s: Int) =
        ZonedDateTime.of(2026, 12, d, h, mi, s, 0, utc).toInstant().toEpochMilli()
    private val now = at(2, 10, 0, 0)

    private val records = listOf(
        GestureRecord(at(2, 6, 59, 29), "label3", 0.99f, 15.0, "cnn-v1-e12-fp16", "label3", 3),
        GestureRecord(at(2, 6, 59, 23), "label6", 0.90f, 21.0, "cnn-v1-e12-fp16", "none", 2),
        GestureRecord(at(1, 19, 29, 55), "label2", 0.80f, 16.0, "cnn-v1-e12-fp16", "label2", 1),
    )

    private fun show(
        shown: List<GestureRecord> = records,
        filter: String? = null,
        picked: MutableList<String?> = mutableListOf(),
    ) {
        val state = HistoryUiState.from(records, filter, ActionDispatcher.DEFAULT_MAPPING)
            .copy(shown = shown)
        rule.setContent {
            RadarSenseTheme {
                HistoryScreen(
                    state = state,
                    onFilterChange = { picked += it },
                    onClear = {},
                    nowMs = now,
                    zone = utc,
                )
            }
        }
    }

    @Test
    fun rowsShowTheCommandAndNotTheLabel() {
        show()
        rule.onNodeWithText("Next slide").assertIsDisplayed()
        rule.onNodeWithText("label3").assertDoesNotExist()
    }

    @Test
    fun theSummaryCountsSavedAndUnexpected() {
        show()
        rule.onNodeWithText("3 saved · 1 not as expected").assertIsDisplayed()
    }

    @Test
    fun everyCommandHasATileWithItsCountIncludingZero() {
        show()
        rule.onNodeWithText("All 3").assertIsDisplayed()
        rule.onNodeWithText("Next slide · 1").assertIsDisplayed()
        rule.onNodeWithText("Play / pause · 0").assertIsDisplayed()
    }

    @Test
    fun tappingATileAsksForThatFilter() {
        val picked = mutableListOf<String?>()
        show(picked = picked)
        rule.onNodeWithText("Next slide · 1").performClick()
        rule.onNodeWithText("All 3").performClick()
        assertEquals(listOf<String?>("label3", null), picked)
    }

    @Test
    fun rowsAreGroupedUnderDayHeaders() {
        show()
        rule.onNodeWithText("Today").assertIsDisplayed()
        rule.onNodeWithText("Yesterday").assertIsDisplayed()
    }

    @Test
    fun aRowShowsConfidenceAndTimeWhileItsDetailsAreHidden() {
        show()
        rule.onNodeWithText("0.99").assertIsDisplayed()
        rule.onNodeWithText("06:59:29").assertIsDisplayed()
        rule.onNodeWithText("cnn-v1-e12-fp16").assertDoesNotExist()
    }

    @Test
    fun tappingARowOpensItsDetails() {
        show()
        rule.onNodeWithText("Next slide").performClick()
        rule.onNodeWithText("cnn-v1-e12-fp16").assertIsDisplayed()
        rule.onNodeWithText("label3").assertIsDisplayed()
        rule.onNodeWithText("15 ms").assertIsDisplayed()
        rule.onNodeWithText("2 Dec 2026, 06:59:29").assertIsDisplayed()
    }

    @Test
    fun openingASecondRowClosesTheFirst() {
        show()
        rule.onNodeWithText("Next slide").performClick()
        rule.onNodeWithText("Previous slide").performClick()
        rule.onNodeWithText("2 Dec 2026, 06:59:29").assertDoesNotExist()
        rule.onNodeWithText("1 Dec 2026, 19:29:55").assertIsDisplayed()
    }

    @Test
    fun aWrongPredictionIsMarkedInWordsNotJustColour() {
        show()
        rule.onNodeWithText("Expected: No gesture").assertIsDisplayed()
    }

    @Test
    fun anEmptyHistoryExplainsItself() {
        val empty = HistoryUiState.from(emptyList(), null, ActionDispatcher.DEFAULT_MAPPING)
        rule.setContent { RadarSenseTheme { HistoryScreen(empty, onFilterChange = {}, onClear = {}, nowMs = now, zone = utc) } }
        rule.onNodeWithText("Nothing saved yet. Gestures that fire are kept here.").assertIsDisplayed()
    }
}
