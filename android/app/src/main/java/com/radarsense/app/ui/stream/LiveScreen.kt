package com.radarsense.app.ui.stream

import com.radarsense.app.ui.components.Spinner
import com.radarsense.app.ui.components.ScreenTitle
import com.radarsense.app.ui.components.EmptyState
import com.radarsense.app.R
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.Spacer
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.LiveRegionMode
import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Surface
import androidx.compose.ui.Alignment
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextAlign
import com.radarsense.app.domain.Action
import com.radarsense.app.domain.ActionDispatcher
import com.radarsense.app.domain.LiveFormat
import java.util.Locale
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import kotlinx.coroutines.delay
import androidx.compose.runtime.setValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.radarsense.app.domain.Frame
import com.radarsense.app.ui.components.Caption
import com.radarsense.app.ui.components.RadarCard
import com.radarsense.app.ui.theme.Hairline
import com.radarsense.app.ui.theme.Radii
import com.radarsense.app.ui.theme.RadarTheme
import com.radarsense.app.ui.components.InfoCard
import com.radarsense.app.ui.components.Value
import kotlinx.coroutines.flow.StateFlow

@Composable
fun LiveScreen(
    state: StreamUiState,
    frames: StateFlow<Frame?>,
    modifier: Modifier = Modifier,
    /** The action mapping in use. It decides which command is shown for a gesture. */
    mapping: Map<String, Action> = ActionDispatcher.DEFAULT_MAPPING,
    /** The moment used for "12 s ago". Tests pass a fixed one; the app passes null and the screen keeps time itself. */
    nowMs: Long? = null,
    /** Called by the button on the empty heatmap. */
    onOpenConnect: () -> Unit = {},
) {
    var tick by remember { mutableLongStateOf(System.currentTimeMillis()) }
    if (nowMs == null) {
        LaunchedEffect(Unit) {
            while (true) {
                delay(1_000)
                tick = System.currentTimeMillis()
            }
        }
    }
    val now = nowMs ?: tick
    Column(
        modifier = modifier.verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            ScreenTitle("Live", Modifier.padding(end = 12.dp))
            Row(Modifier.weight(1f), horizontalArrangement = Arrangement.End, verticalAlignment = Alignment.CenterVertically) {
                if (state.status is StreamStatus.Connecting || state.status is StreamStatus.Reconnecting) {
                    Spinner()
                    Spacer(Modifier.width(8.dp))
                }
                Text(
                    LiveFormat.status(statusText(state.status)),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.End,
                )
            }
        }
        Heatmap(
            frames,
            Modifier.fillMaxWidth(),
            placeholder = "Start a stream on Connect to see the radar.",
            onOpenConnect = onOpenConnect,
        )
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("Doppler →", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text("↑ Range", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Row(Modifier.fillMaxWidth().height(IntrinsicSize.Max), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            InfoCard("Fired", Modifier.weight(1f).fillMaxHeight()) {
                Value(
                    LiveFormat.command(state.fired, mapping),
                    modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                    color = if (LiveFormat.isStale(state.firedAtMs, now)) {
                        MaterialTheme.colorScheme.onSurfaceVariant
                    } else {
                        Color.Unspecified
                    },
                )
                LiveFormat.firedAge(state.firedAtMs, now).takeIf { it.isNotEmpty() }?.let { Caption(it) }
                LiveFormat.firedDetail(state.fired, state.latencyMs).takeIf { it.isNotEmpty() }?.let { Caption(it) }
            }
            InfoCard("Expected", Modifier.weight(1f).fillMaxHeight()) {
                Value(LiveFormat.expectedTitle(state.expected, mapping))
                Caption(LiveFormat.expectedNote(state.expected, state.fired))
            }
        }
        InfoCard("Prediction", Modifier.fillMaxWidth()) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Value(LiveFormat.command(state.prediction, mapping), Modifier.weight(1f))
                Value(LiveFormat.percent(state.confidence))
            }
            if (state.modelStarting) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Spinner()
                    Caption("Model starting")
                }
            }
            LinearProgressIndicator(
                progress = { state.confidence.coerceIn(0f, 1f) },
                modifier = Modifier.fillMaxWidth(),
                gapSize = 0.dp,
                drawStopIndicator = {},
            )
        }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Tile("%.1f".format(Locale.ROOT, state.fps), "frames/s", Modifier.weight(1f))
            Tile("${state.framesReceived}", "frames", Modifier.weight(1f))
            Tile("${state.lostFrameResets}", "resets", Modifier.weight(1f))
        }
        Caption(LiveFormat.windows(state.windowsClassified, state.droppedWindows))
    }
}

@Composable
private fun Tile(value: String, label: String, modifier: Modifier) {
    RadarCard(modifier = modifier, radius = Radii.Tile) {
        Column(Modifier.fillMaxWidth().padding(vertical = 12.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Value(value)
            Text(label, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

/**
 * Draws channel 0 of the newest frame. The bitmap and the colour array are created once; each frame only refills
 * them. The frame is read inside the draw block, so a new frame redraws the canvas without recomposing the screen.
 */
@Composable
fun Heatmap(
    frames: StateFlow<Frame?>,
    modifier: Modifier = Modifier,
    placeholder: String? = null,
    onOpenConnect: (() -> Unit)? = null,
) {
    val renderer = remember { HeatmapRenderer() }
    val frame by frames.collectAsStateWithLifecycle()
    Box(
        modifier
            .aspectRatio(1f)
            .clip(RoundedCornerShape(Radii.Card))
            .border(Hairline.Width, RadarTheme.hairline, RoundedCornerShape(Radii.Card))
            .semantics {
                contentDescription = if (frame == null) "Radar heatmap, no data yet" else "Radar heatmap, updating live"
            },
        contentAlignment = Alignment.Center,
    ) {
        Canvas(Modifier.fillMaxSize()) {
            frame?.let(renderer::update)
            drawImage(
                image = renderer.image,
                dstSize = IntSize(size.width.toInt(), size.height.toInt()),
                filterQuality = FilterQuality.None, // sharp cells, no blur
            )
        }
        if (frame == null && placeholder != null) {
            EmptyState(
                icon = R.drawable.ic_nav_live,
                message = placeholder,
                actionLabel = onOpenConnect?.let { "Go to Connect" },
                onAction = onOpenConnect,
                modifier = Modifier.padding(12.dp),
                color = Color(0xFFE5E5EA), // the heatmap is dark in both themes
            )
        }
    }
}

private class HeatmapRenderer {
    private val bitmap = Bitmap.createBitmap(Frame.SIZE, Frame.SIZE, Bitmap.Config.ARGB_8888)
    private val argb = IntArray(Frame.CHANNEL_PIXELS)
    private var last: Frame? = null
    val image: ImageBitmap = bitmap.asImageBitmap()

    init {
        bitmap.eraseColor(HeatmapPalette.lut[0])
    }

    fun update(frame: Frame) {
        if (frame === last) return
        HeatmapPalette.fillChannel0(frame.pixels, argb)
        bitmap.setPixels(argb, 0, Frame.SIZE, 0, 0, Frame.SIZE, Frame.SIZE)
        last = frame
    }
}
