package com.radarsense.app.ui

import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasProgressBarRangeInfo
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import com.radarsense.app.domain.ActionState
import com.radarsense.app.domain.Frame
import com.radarsense.app.ui.actions.ActionsScreen
import com.radarsense.app.ui.history.HistoryScreen
import com.radarsense.app.ui.history.HistoryUiState
import com.radarsense.app.ui.settings.SettingsScreen
import com.radarsense.app.ui.settings.SettingsUiState
import com.radarsense.app.ui.stream.ConnectScreen
import com.radarsense.app.ui.stream.LiveScreen
import com.radarsense.app.ui.stream.StreamStatus
import com.radarsense.app.ui.stream.StreamUiState
import com.radarsense.app.ui.theme.RadarSenseTheme
import kotlinx.coroutines.flow.MutableStateFlow
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test

class EmptyAndLoadingStatesTest {
    @get:Rule
    val rule = createComposeRule()

    private val spinner = hasProgressBarRangeInfo(ProgressBarRangeInfo.Indeterminate)

    @Test
    fun historyWithNothingSavedPointsTheWayToConnect() {
        var opened = 0
        rule.setContent {
            RadarSenseTheme {
                HistoryScreen(HistoryUiState(), onFilterChange = {}, onClear = {}, onOpenConnect = { opened++ })
            }
        }
        rule.onNodeWithText("Nothing saved yet. Gestures that fire are kept here.").assertIsDisplayed()
        rule.onNodeWithText("Go to Connect").performClick()
        assertEquals(1, opened)
    }

    @Test
    fun historyShowsGreyRowsWhileLoadingAndNotTheEmptyMessage() {
        rule.setContent {
            RadarSenseTheme {
                HistoryScreen(HistoryUiState(loading = true), onFilterChange = {}, onClear = {})
            }
        }
        rule.onNodeWithTag("history-loading").assertIsDisplayed()
        rule.onNodeWithText("Nothing saved yet. Gestures that fire are kept here.").assertDoesNotExist()
    }

    @Test
    fun liveBeforeAStreamOffersTheWayToConnect() {
        var opened = 0
        rule.setContent {
            RadarSenseTheme {
                LiveScreen(StreamUiState(), MutableStateFlow<Frame?>(null), nowMs = 0L, onOpenConnect = { opened++ })
            }
        }
        rule.onNodeWithText("Start a stream on Connect to see the radar.").assertIsDisplayed()
        rule.onNodeWithText("Go to Connect").performClick()
        assertEquals(1, opened)
    }

    @Test
    fun liveShowsASpinnerWhileConnecting() {
        rule.setContent {
            RadarSenseTheme {
                LiveScreen(StreamUiState(status = StreamStatus.Connecting), MutableStateFlow<Frame?>(null), nowMs = 0L)
            }
        }
        rule.onNode(spinner).assertIsDisplayed()
    }

    @Test
    fun liveShowsNoSpinnerOnceTheModelIsRunning() {
        rule.setContent {
            RadarSenseTheme {
                LiveScreen(StreamUiState(status = StreamStatus.Streaming, windowsClassified = 1), MutableStateFlow<Frame?>(null), nowMs = 0L)
            }
        }
        rule.onNode(spinner).assertDoesNotExist()
    }

    @Test
    fun actionsBeforeAnyGestureSaysSoAndOffersConnect() {
        var opened = 0
        rule.setContent {
            RadarSenseTheme {
                ActionsScreen(ActionState(), anythingFired = false, onOpenConnect = { opened++ })
            }
        }
        rule.onNodeWithText("No gesture has fired yet. Start a stream to move the slides and lights.").assertIsDisplayed()
        rule.onNodeWithText("Go to Connect").performClick()
        assertEquals(1, opened)
    }

    @Test
    fun actionsHidesTheHintOnceAGestureHasFired() {
        rule.setContent { RadarSenseTheme { ActionsScreen(ActionState(), anythingFired = true) } }
        rule.onNodeWithText("Go to Connect").assertDoesNotExist()
    }

    @Test
    fun connectShowsASpinnerInTheStatusWhileConnecting() {
        rule.setContent {
            RadarSenseTheme {
                ConnectScreen(
                    state = StreamUiState(status = StreamStatus.Connecting),
                    onServerUrlChange = {}, onUserChange = {}, onGestureChange = {}, onStart = {}, onStop = {},
                )
            }
        }
        rule.onNode(spinner).assertIsDisplayed()
    }

    @Test
    fun liveShowsModelStartingUntilTheFirstWindowIsClassified() {
        rule.setContent {
            RadarSenseTheme {
                LiveScreen(StreamUiState(status = StreamStatus.Streaming, windowsClassified = 0), MutableStateFlow<Frame?>(null), nowMs = 0L)
            }
        }
        rule.onNodeWithText("Model starting").performScrollTo().assertIsDisplayed()
        rule.onNode(spinner).performScrollTo().assertIsDisplayed()
    }

    @Test
    fun liveHidesModelStartingOnceTheModelHasAnswered() {
        rule.setContent {
            RadarSenseTheme {
                LiveScreen(StreamUiState(status = StreamStatus.Streaming, windowsClassified = 3), MutableStateFlow<Frame?>(null), nowMs = 0L)
            }
        }
        rule.onNodeWithText("Model starting").assertDoesNotExist()
    }

    @Test
    fun connectShowsNoSpinnerWhenIdle() {
        rule.setContent {
            RadarSenseTheme {
                ConnectScreen(
                    state = StreamUiState(),
                    onServerUrlChange = {}, onUserChange = {}, onGestureChange = {}, onStart = {}, onStop = {},
                )
            }
        }
        rule.onNode(spinner).assertDoesNotExist()
    }

    @Test
    fun theUpdateCheckShowsASpinnerWhileItRuns() {
        rule.setContent {
            RadarSenseTheme {
                SettingsScreen(
                    state = SettingsUiState(checkingForUpdate = true),
                    onServerUrlChange = {}, onThresholdChange = {}, onCooldownChange = {}, onActionChange = { _, _ -> },
                    onSave = {}, onReset = {}, onCheckForUpdate = {},
                )
            }
        }
        // The model card is closed by default, so open it first.
        // "Model" sits below the fold, and a click outside the viewport misses, so scroll to it first.
        rule.onNodeWithText("Model").performScrollTo().performClick()
        rule.onNode(spinner).performScrollTo().assertIsDisplayed()
    }
}
