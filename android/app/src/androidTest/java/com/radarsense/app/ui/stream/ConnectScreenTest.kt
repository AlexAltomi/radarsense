package com.radarsense.app.ui.stream

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import com.radarsense.app.ui.theme.RadarSenseTheme
import org.junit.Rule
import org.junit.Test

class ConnectScreenTest {
    @get:Rule
    val rule = createComposeRule()

    private fun show(state: StreamUiState) {
        rule.setContent {
            RadarSenseTheme {
                ConnectScreen(
                    state = state,
                    onServerUrlChange = {},
                    onUserChange = {},
                    onGestureChange = {},
                    onStart = {},
                    onStop = {},
                )
            }
        }
    }

    @Test
    fun stoppedSaysNotConnectedAndHowToStart() {
        show(StreamUiState())
        rule.onNodeWithText("Not connected").assertIsDisplayed()
        rule.onNodeWithText("Press Start to replay a recording.").assertIsDisplayed()
        rule.onNodeWithText("Start").assertIsEnabled()
        rule.onNodeWithText("Stop").assertIsNotEnabled()
    }

    @Test
    fun streamingSaysStreamingAndOffersARestart() {
        show(StreamUiState(status = StreamStatus.Streaming))
        rule.onNodeWithText("Streaming").assertIsDisplayed()
        rule.onNodeWithText("Restart").assertIsDisplayed()
        rule.onNodeWithText("Stop").assertIsEnabled()
    }

    @Test
    fun aFailureShowsItsReason() {
        show(StreamUiState(status = StreamStatus.Failed("boom")))
        rule.onNodeWithText("Couldn't stream").assertIsDisplayed()
        rule.onNodeWithText("boom").assertIsDisplayed()
    }

    @Test
    fun theReplayFieldsAreLabelled() {
        show(StreamUiState())
        rule.onNodeWithText("Server URL").assertIsDisplayed()
        rule.onNodeWithText("User").assertIsDisplayed()
        rule.onNodeWithText("Gesture").assertIsDisplayed()
    }

    @Test
    fun theClassesAreHiddenUntilYouOpenThem() {
        show(StreamUiState(classes = listOf("none", "label1", "label2", "label3", "label6", "label7")))
        rule.onNodeWithText("Model classes").assertIsDisplayed()
        rule.onNodeWithText("6 classes").assertIsDisplayed()
        rule.onNodeWithText("label3").assertDoesNotExist()

        rule.onNodeWithText("Model classes").performClick()

        rule.onNodeWithText("label3").assertIsDisplayed()
        rule.onNodeWithText("Next slide").assertIsDisplayed()
        rule.onNodeWithText("No gesture").assertIsDisplayed()
    }

    @Test
    fun noClassesSectionBeforeTheServerHasSentThem() {
        show(StreamUiState())
        rule.onNodeWithText("Model classes").assertDoesNotExist()
    }
}
