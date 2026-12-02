package com.radarsense.app.ui

import androidx.compose.runtime.Composable
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.isHeading
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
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
import com.radarsense.app.ui.testing.WithFontScale
import com.radarsense.app.ui.testing.assertEveryTapTargetIs48dp
import com.radarsense.app.ui.theme.RadarSenseTheme
import kotlinx.coroutines.flow.MutableStateFlow
import org.junit.Rule
import org.junit.Test

/** Screen reader text, tap size and large text, checked on every screen. */
class AccessibilityTest {
    @get:Rule
    val rule = createComposeRule()

    private val noFrames = MutableStateFlow<Frame?>(null)

    private fun connect(scale: Float = 1f) = rule.setContent {
        RadarSenseTheme {
            WithFontScale(scale) {
                ConnectScreen(
                    state = StreamUiState(classes = listOf("none", "label1")),
                    onServerUrlChange = {}, onUserChange = {}, onGestureChange = {}, onStart = {}, onStop = {},
                )
            }
        }
    }

    private fun live(scale: Float = 1f) = rule.setContent {
        RadarSenseTheme { WithFontScale(scale) { LiveScreen(StreamUiState(status = StreamStatus.Streaming), noFrames, nowMs = 0L) } }
    }

    private fun actions(scale: Float = 1f, lightsOn: Boolean = true) = rule.setContent {
        RadarSenseTheme {
            WithFontScale(scale) {
                ActionsScreen(ActionState(lights = List(2) { lightsOn }), anythingFired = true)
            }
        }
    }

    private fun history(scale: Float = 1f) = rule.setContent {
        RadarSenseTheme { WithFontScale(scale) { HistoryScreen(HistoryUiState(), onFilterChange = {}, onClear = {}) } }
    }

    private fun settings(scale: Float = 1f) = rule.setContent {
        RadarSenseTheme {
            WithFontScale(scale) {
                SettingsScreen(
                    state = SettingsUiState(),
                    onServerUrlChange = {}, onThresholdChange = {}, onCooldownChange = {}, onActionChange = { _, _ -> },
                    onSave = {}, onReset = {}, onCheckForUpdate = {},
                )
            }
        }
    }

    private fun every(block: (Float) -> Unit) = listOf(block)

    // ----- headings -----

    @Test fun connectTitleIsAHeading() { connect(); rule.onNode(isHeading()).assertIsDisplayed() }
    @Test fun liveTitleIsAHeading() { live(); rule.onNode(isHeading()).assertIsDisplayed() }
    @Test fun actionsTitleIsAHeading() { actions(); rule.onNode(isHeading()).assertIsDisplayed() }
    @Test fun historyTitleIsAHeading() { history(); rule.onNode(isHeading()).assertIsDisplayed() }
    @Test fun settingsTitleIsAHeading() { settings(); rule.onNode(isHeading()).assertIsDisplayed() }

    // ----- spoken descriptions -----

    @Test
    fun theHeatmapIsDescribedWhenThereIsNoData() {
        live()
        rule.onNodeWithContentDescription("Radar heatmap, no data yet").assertExists()
    }

    @Test
    fun theSlidePreviewIsDescribedWithItsNumber() {
        actions()
        rule.onNodeWithContentDescription("Slide preview, slide 1 of 5").assertExists()
    }

    @Test
    fun everyLampSaysItsNumberAndState() {
        actions(lightsOn = true)
        rule.onNodeWithContentDescription("Lamp 1 of 2, on").assertExists()
        rule.onNodeWithContentDescription("Lamp 2 of 2, on").assertExists()
    }

    @Test
    fun theLampsSayOffWhenTheLightsAreOff() {
        actions(lightsOn = false)
        rule.onNodeWithContentDescription("Lamp 1 of 2, off").assertExists()
    }

    // ----- tap size -----

    @Test fun connectTapTargetsAre48dp() { connect(); rule.assertEveryTapTargetIs48dp() }
    @Test fun liveTapTargetsAre48dp() { live(); rule.assertEveryTapTargetIs48dp() }
    // Actions only shows state: nothing on it is tappable, and that is checked, not assumed.
    @Test fun actionsTapTargetsAre48dp() { actions(); rule.assertEveryTapTargetIs48dp(requireAny = false) }
    @Test fun historyTapTargetsAre48dp() { history(); rule.assertEveryTapTargetIs48dp() }
    @Test fun settingsTapTargetsAre48dp() { settings(); rule.assertEveryTapTargetIs48dp() }

    // ----- largest font size -----

    @Test
    fun connectWorksAtTheLargestFontSize() {
        connect(2f)
        for (text in listOf("Connect", "Replay source", "Start", "Stop")) {
            rule.onNodeWithText(text).performScrollTo().assertIsDisplayed()
        }
    }

    @Test
    fun liveWorksAtTheLargestFontSize() {
        live(2f)
        for (text in listOf("Fired", "Expected", "Prediction", "frames/s", "resets")) {
            rule.onNodeWithText(text).performScrollTo().assertIsDisplayed()
        }
    }

    @Test
    fun actionsWorksAtTheLargestFontSize() {
        actions(2f)
        for (text in listOf("Slides", "Playback", "Lights", "Turn lights on")) {
            rule.onNodeWithText(text).performScrollTo().assertIsDisplayed()
        }
    }

    @Test
    fun historyWorksAtTheLargestFontSize() {
        history(2f)
        rule.onNodeWithText("History").assertIsDisplayed()
        rule.onNodeWithText("Nothing saved yet. Gestures that fire are kept here.").assertIsDisplayed()
    }

    @Test
    fun settingsWorksAtTheLargestFontSize() {
        settings(2f)
        for (text in listOf("Connection", "Detection", "Gesture actions", "Save", "Reset to defaults")) {
            rule.onNodeWithText(text).performScrollTo().assertIsDisplayed()
        }
    }
}
