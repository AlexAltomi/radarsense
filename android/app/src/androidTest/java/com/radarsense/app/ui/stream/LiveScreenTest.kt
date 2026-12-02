package com.radarsense.app.ui.stream

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.toPixelMap
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.captureToImage
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.onRoot
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.radarsense.app.domain.Frame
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

    @Test
    fun showsEveryFieldOfTheState() {
        val state = StreamUiState(
            status = StreamStatus.Streaming,
            expected = "swipe_left",
            prediction = "swipe_right",
            confidence = 0.93f,
            fired = "push",
            fireCount = 2,
            latencyMs = 120.0,
            windowsClassified = 12,
            droppedWindows = 3,
            fps = 25.0,
            framesReceived = 400,
            lostFrameResets = 1,
        )
        rule.setContent { LiveScreen(state, MutableStateFlow<Frame?>(null)) }

        rule.onNodeWithText("Expected: swipe_left").assertIsDisplayed()
        rule.onNodeWithText("Prediction: swipe_right (93%)").assertIsDisplayed()
        rule.onNodeWithText("Fired: push x2 · 120 ms").assertIsDisplayed()
        rule.onNodeWithText("12 windows classified · 3 dropped (classifier busy)").assertIsDisplayed()
        rule.onNodeWithText("Status: streaming").assertIsDisplayed()
        rule.onNodeWithText("%.1f fps · %d frames · %d buffer resets after lost frames".format(25.0, 400, 1))
            .assertIsDisplayed()
    }

    @Test
    fun beforeTheFirstFireItShowsNoCountAndNoLatency() {
        rule.setContent { LiveScreen(StreamUiState(), MutableStateFlow<Frame?>(null)) }

        rule.onNodeWithText("Fired: -").assertIsDisplayed()
        rule.onNodeWithText("Prediction: - (0%)").assertIsDisplayed()
        rule.onNodeWithText("Status: stopped").assertIsDisplayed()
    }

    @Test
    fun aFailedStreamShowsItsReason() {
        rule.setContent { LiveScreen(StreamUiState(status = StreamStatus.Failed("boom")), MutableStateFlow<Frame?>(null)) }

        rule.onNodeWithText("Status: error: boom").assertIsDisplayed()
    }

    @Test
    fun theScreenFollowsNewStatesAsTheyArrive() {
        var state by mutableStateOf(StreamUiState(status = StreamStatus.Connecting))
        rule.setContent { LiveScreen(state, MutableStateFlow<Frame?>(null)) }
        rule.onNodeWithText("Status: connecting").assertIsDisplayed()

        rule.runOnIdle { state = state.copy(status = StreamStatus.Streaming, fired = "push", fireCount = 1) }

        rule.onNodeWithText("Status: streaming").assertIsDisplayed()
        rule.onNodeWithText("Fired: push x1").assertIsDisplayed()
    }

    @Test
    fun theHeatmapRedrawsWhenANewFrameArrives() {
        val frames = MutableStateFlow<Frame?>(null)
        rule.setContent { LiveScreen(StreamUiState(), frames) }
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
