package com.radarsense.app.ui.actions

import com.radarsense.app.ui.theme.rememberReducedMotion
import com.radarsense.app.ui.theme.Motion
import com.radarsense.app.ui.components.ScreenTitle
import com.radarsense.app.ui.components.RadarCard
import com.radarsense.app.ui.components.EmptyState
import com.radarsense.app.R
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.animation.core.spring
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.radarsense.app.domain.Action
import com.radarsense.app.domain.ActionDispatcher
import com.radarsense.app.domain.ActionHints
import com.radarsense.app.domain.ActionState
import com.radarsense.app.domain.actionTitle
import com.radarsense.app.ui.components.Caption
import com.radarsense.app.ui.theme.Radii
import com.radarsense.app.ui.components.InfoCard
import com.radarsense.app.ui.components.Value

/** Colours of the lights card. The dimmed room is a dark card, so its text has its own pair of colours (checked for contrast in a test). */
internal object LightsPalette {
    val LampOn = Color(0xFFFFD60A)
    val LampOff = Color(0xFF8E8E93)
    val RoomDark = Color(0xFF2C2C2E)
    val InkDark = Color.White
    val InkSoftDark = Color(0xFFAEAEB2)
}

/**
 * The deck, the playback indicator and the lamps, all driven by [ActionState]. Every card also says which gesture
 * triggers its actions, from the mapping in use.
 */
@Composable
fun ActionsScreen(
    state: ActionState,
    modifier: Modifier = Modifier,
    mapping: Map<String, Action> = ActionDispatcher.DEFAULT_MAPPING,
    /** False until a gesture has fired; the screen then explains why nothing has moved. */
    anythingFired: Boolean = true,
    onOpenConnect: () -> Unit = {},
) {
    Column(
        modifier = modifier.verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        ScreenTitle("Actions")
        if (!anythingFired) {
            RadarCard(Modifier.fillMaxWidth()) {
                EmptyState(
                    icon = R.drawable.ic_nav_actions,
                    message = "No gesture has fired yet. Start a stream to move the slides and lights.",
                    actionLabel = "Go to Connect",
                    onAction = onOpenConnect,
                )
            }
        }
        SlidesCard(state.slide, mapping)
        PlaybackCard(state.playing, mapping)
        LightsCard(state.lights.any { it }, mapping)
    }
}

@Composable
private fun SlidesCard(slide: Int, mapping: Map<String, Action>) {
    val reduced = rememberReducedMotion()
    InfoCard("Slides", Modifier.fillMaxWidth()) {
        // The slide slides in from the side it came from, so that next and previous feel different.
        AnimatedContent(
            targetState = slide,
            transitionSpec = {
                val forward = targetState > initialState
                val long = Motion.durationMillis(250, reduced)
                val short = Motion.durationMillis(150, reduced)
                (slideInHorizontally(tween(long)) { if (forward) it else -it } + fadeIn(tween(long))) togetherWith
                    (slideOutHorizontally(tween(long)) { if (forward) -it else it } + fadeOut(tween(short)))
            },
            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(Radii.InsideCard)),
            label = "slide",
        ) { number ->
            Box(
                Modifier
                    .fillMaxWidth()
                    .aspectRatio(16f / 9f)
                    .clip(RoundedCornerShape(Radii.InsideCard))
                    .background(MaterialTheme.colorScheme.background)
                    .clearAndSetSemantics {
                        contentDescription = "Slide preview, slide $number of ${ActionDispatcher.SLIDE_COUNT}"
                    },
                contentAlignment = Alignment.Center,
            ) {
                Text("$number", style = MaterialTheme.typography.displayMedium)
            }
        }
        Row(
            Modifier.fillMaxWidth().padding(vertical = 4.dp).clearAndSetSemantics {},
            horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            for (number in 1..ActionDispatcher.SLIDE_COUNT) {
                val width by animateFloatAsState(if (number == slide) 24f else 8f, animationSpec = Motion.spec(reduced, spring<Float>()), label = "dot")
                val color by animateColorAsState(
                    if (number == slide) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant,
                    animationSpec = Motion.spec(reduced, spring<Color>()),
                    label = "dotColor",
                )
                Box(Modifier.height(8.dp).width(width.dp).clip(CircleShape).background(color))
            }
        }
        Value("Slide $slide of ${ActionDispatcher.SLIDE_COUNT}")
        Row(Modifier.fillMaxWidth().padding(top = 4.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            ActionRow(Action.PreviousSlide, actionTitle(Action.PreviousSlide), mapping, Modifier.weight(1f))
            ActionRow(Action.NextSlide, actionTitle(Action.NextSlide), mapping, Modifier.weight(1f))
        }
    }
}

@Composable
private fun PlaybackCard(playing: Boolean, mapping: Map<String, Action>) {
    val reduced = rememberReducedMotion()
    InfoCard("Playback", Modifier.fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            val scale by animateFloatAsState(if (playing) 1f else 0.92f, animationSpec = Motion.spec(reduced, spring<Float>()), label = "playScale")
            Box(
                Modifier.size(44.dp).scale(scale).clip(CircleShape).background(MaterialTheme.colorScheme.primary).clearAndSetSemantics {},
                contentAlignment = Alignment.Center,
            ) {
                if (playing) {
                    // Two bars: the pause symbol is not in the core icon set.
                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        repeat(2) {
                            Box(Modifier.size(width = 5.dp, height = 18.dp).clip(RoundedCornerShape(2.dp)).background(MaterialTheme.colorScheme.onPrimary))
                        }
                    }
                } else {
                    Icon(Icons.Filled.PlayArrow, contentDescription = null, tint = MaterialTheme.colorScheme.onPrimary)
                }
            }
            Value(if (playing) "Playing" else "Paused")
        }
        ActionRow(Action.PlayPause, actionTitle(Action.PlayPause), mapping, Modifier.padding(top = 4.dp))
    }
}

@Composable
private fun LightsCard(on: Boolean, mapping: Map<String, Action>) {
    val reduced = rememberReducedMotion()
    val fade = Motion.durationMillis(300, reduced)
    // The whole card dims when the lights are off, like a room.
    val room by animateColorAsState(if (on) MaterialTheme.colorScheme.surface else LightsPalette.RoomDark, tween(fade), label = "room")
    val ink by animateColorAsState(if (on) MaterialTheme.colorScheme.onSurface else LightsPalette.InkDark, tween(fade), label = "ink")
    val inkSoft by animateColorAsState(
        if (on) MaterialTheme.colorScheme.onSurfaceVariant else LightsPalette.InkSoftDark, tween(fade), label = "inkSoft",
    )
    InfoCard("Lights", Modifier.fillMaxWidth(), color = room, titleColor = inkSoft) {
        Row(horizontalArrangement = Arrangement.spacedBy(20.dp), verticalAlignment = Alignment.CenterVertically) {
            repeat(ActionDispatcher.LIGHT_COUNT) { index -> Lamp(on, index, ActionDispatcher.LIGHT_COUNT) }
            Value(if (on) "Lights on" else "Lights off", color = ink)
        }
        Row(Modifier.fillMaxWidth().padding(top = 4.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            ActionRow(Action.LightsOff, "Turn lights off", mapping, Modifier.weight(1f), ink, inkSoft)
            ActionRow(Action.LightsOn, "Turn lights on", mapping, Modifier.weight(1f), ink, inkSoft)
        }
    }
}

@Composable
private fun Lamp(on: Boolean, index: Int, total: Int) {
    val fade = Motion.durationMillis(300, rememberReducedMotion())
    val glow by animateFloatAsState(if (on) 1f else 0f, tween(fade), label = "glow")
    val bulb by animateColorAsState(if (on) LightsPalette.LampOn else LightsPalette.LampOff, tween(fade), label = "bulb")
    Box(
        Modifier.size(56.dp).clearAndSetSemantics {
            contentDescription = "Lamp ${index + 1} of $total, ${if (on) "on" else "off"}"
        },
        contentAlignment = Alignment.Center,
    ) {
        Box(
            Modifier
                .size(56.dp)
                .alpha(glow)
                .background(Brush.radialGradient(listOf(LightsPalette.LampOn.copy(alpha = 0.55f), Color.Transparent)), CircleShape),
        )
        Box(Modifier.size(26.dp).clip(CircleShape).background(bulb))
    }
}

/** An action's name with the gesture that triggers it. */
@Composable
private fun ActionRow(
    action: Action,
    title: String,
    mapping: Map<String, Action>,
    modifier: Modifier = Modifier,
    titleColor: Color = MaterialTheme.colorScheme.onSurface,
    hintColor: Color = MaterialTheme.colorScheme.onSurfaceVariant,
) {
    Column(modifier, verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(title, style = MaterialTheme.typography.bodyMedium, color = titleColor, textAlign = TextAlign.Start)
        Caption(ActionHints.trigger(action, mapping), color = hintColor)
    }
}
