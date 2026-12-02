package com.radarsense.app.ui.stream

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.toPixelMap
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.captureToImage
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.onRoot
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.radarsense.app.domain.Frame
import com.radarsense.app.ui.theme.RadarSenseTheme
import kotlinx.coroutines.flow.MutableStateFlow
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/**
 * UI test of the Live screen with a fake stream: no network, no ViewModel, no classifier. The screen only draws the
 * state and the frames it is given, so a fake state and a fake frame flow are enough to check what the user sees.
 */
@RunWith(AndroidJUnit4::class)
class LiveScreenTest {
    @get:Rule
    val rule = createComposeRule()

    private fun frame(magnitude: Int) = Frame(
        seq = 0L, serverTimeMs = 0L, label = Frame.UNKNOWN_LABEL, flags = 0,
        pixels = ByteArray(Frame.PAYLOAD_BYTES) { magnitude.toByte() },
        receivedAtNanos = 0L,
    )

    /** How many pixels of the rendered screen have exactly this colour. */
    private fun pixelsWithColour(argb: Int): Int {
        val map = rule.onRoot().captureToImage().toPixelMap()
        val wanted = Color(argb)
        var count = 0
        for (y in 0 until map.height) for (x in 0 until map.width) if (map[x, y] == wanted) count++
        return count
    }

    private val streaming = StreamUiState(
        status = StreamStatus.Streaming,
        expected = "label2",
        prediction = "label3",
        confidence = 0.93f,
        fired = "label3",
        fireCount = 2,
        latencyMs = 120.0,
        windowsClassified = 12,
        droppedWindows = 3,
        fps = 25.0,
        framesReceived = 400,
        lostFrameResets = 1,
    )

    private fun show(state: StreamUiState, nowMs: Long? = null) {
        rule.setContent { RadarSenseTheme { LiveScreen(state, MutableStateFlow<Frame?>(null), nowMs = nowMs) } }
    }

    @Test
    fun theFiredCardSaysHowLongAgoItFired() {
        show(streaming.copy(firedAtMs = 1_000L), nowMs = 13_000L)
        rule.onNodeWithText("12 s ago").assertIsDisplayed()
        rule.onNodeWithText("Reacted in 120 ms").assertIsDisplayed()
    }

    @Test
    fun aFreshFireSaysJustNow() {
        show(streaming.copy(firedAtMs = 1_000L), nowMs = 1_500L)
        rule.onNodeWithText("Just now").assertIsDisplayed()
    }

    @Test
    fun beforeAnyFireThereIsNoAge() {
        show(StreamUiState(), nowMs = 5_000L)
        rule.onNodeWithText("Just now").assertDoesNotExist()
    }

    @Test
    fun theFiredCommandIsShownWithHowFastItReacted() {
        show(streaming)
        rule.onNodeWithText("Fired").assertIsDisplayed()
        rule.onAllNodesWithText("Next slide").assertCountEquals(2) // fired card and prediction
        rule.onNodeWithText("Reacted in 120 ms").assertIsDisplayed()
        rule.onNodeWithText("label3", substring = true).assertDoesNotExist()
    }

    @Test
    fun theExpectedCardSitsBesideItAndSaysWhetherItDiffers() {
        show(streaming)
        rule.onNodeWithText("Expected").assertIsDisplayed()
        rule.onNodeWithText("Previous slide").assertIsDisplayed()
        rule.onNodeWithText("Differs").assertIsDisplayed()
    }

    @Test
    fun aMatchingExpectationSaysMatches() {
        show(streaming.copy(expected = "label3"))
        rule.onNodeWithText("Matches").assertIsDisplayed()
    }

    @Test
    fun thePredictionShowsItsCommandAndPercent() {
        show(streaming)
        rule.onNodeWithText("Prediction").assertIsDisplayed()
        rule.onNodeWithText("93%").assertIsDisplayed()
    }

    @Test
    fun theCountersAreSeparateLabelledTiles() {
        show(streaming)
        rule.onNodeWithText("25.0").assertIsDisplayed()
        rule.onNodeWithText("frames/s").assertIsDisplayed()
        rule.onNodeWithText("400").assertIsDisplayed()
        rule.onNodeWithText("frames").assertIsDisplayed()
        rule.onNodeWithText("1").assertIsDisplayed()
        rule.onNodeWithText("resets").assertIsDisplayed()
        rule.onNodeWithText("12 windows checked · 3 skipped (busy)").assertIsDisplayed()
    }

    @Test
    fun beforeTheFirstFireItWaitsAndSaysHowToStart() {
        show(StreamUiState())
        rule.onNodeWithText("Waiting for a gesture").assertIsDisplayed()
        rule.onNodeWithText("Stopped").assertIsDisplayed()
        rule.onNodeWithText("Start a stream on Connect to see the radar.").assertIsDisplayed()
    }

    @Test
    fun aFailedStreamShowsItsReason() {
        show(StreamUiState(status = StreamStatus.Failed("boom")))
        rule.onNodeWithText("Error: boom").assertIsDisplayed()
    }

    @Test
    fun theScreenFollowsNewStatesAsTheyArrive() {
        var state by mutableStateOf(StreamUiState(status = StreamStatus.Connecting))
        rule.setContent { RadarSenseTheme { LiveScreen(state, MutableStateFlow<Frame?>(null)) } }
        rule.onNodeWithText("Connecting").assertIsDisplayed()

        rule.runOnIdle { state = state.copy(status = StreamStatus.Streaming, fired = "label6", fireCount = 1) }

        rule.onNodeWithText("Streaming").assertIsDisplayed()
        rule.onNodeWithText("Lights off").assertIsDisplayed()
    }

    @Test
    fun theAxesAreNamed() {
        show(streaming)
        rule.onNodeWithText("Doppler →").assertIsDisplayed()
        rule.onNodeWithText("↑ Range").assertIsDisplayed()
    }

    @Test
    fun theHeatmapRedrawsWhenANewFrameArrives() {
        val frames = MutableStateFlow<Frame?>(null)
        rule.setContent { RadarSenseTheme { LiveScreen(StreamUiState(), frames) } }
        val dark = HeatmapPalette.lut[0]
        val bright = HeatmapPalette.lut[255]

        // No frame yet: the heatmap is the darkest colour and there is no bright cell.
        assertEquals(0, pixelsWithColour(bright))
        val darkAtStart = pixelsWithColour(dark)
        assertTrue("an empty heatmap should be dark, got $darkAtStart pixels", darkAtStart > 10_000)

        // A frame of full magnitude fills the whole heatmap with the brightest colour.
        rule.runOnIdle { frames.value = frame(255) }
        rule.waitForIdle()
        val bright1 = pixelsWithColour(bright)
        assertTrue("a full-magnitude frame should fill the heatmap, got $bright1 pixels", bright1 > darkAtStart - 1000)

        // The next frame replaces it.
        rule.runOnIdle { frames.value = frame(0) }
        rule.waitForIdle()
        assertEquals(0, pixelsWithColour(bright))
        assertTrue(pixelsWithColour(dark) > 10_000)
    }
}
