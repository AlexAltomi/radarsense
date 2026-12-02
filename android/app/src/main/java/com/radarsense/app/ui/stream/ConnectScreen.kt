package com.radarsense.app.ui.stream

import com.radarsense.app.ui.components.Spinner
import com.radarsense.app.ui.components.ScreenTitle
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import com.radarsense.app.domain.Action
import com.radarsense.app.domain.ActionDispatcher
import com.radarsense.app.domain.LiveFormat
import com.radarsense.app.domain.ReplayChoices
import com.radarsense.app.ui.components.Caption
import com.radarsense.app.ui.components.ChoiceField
import com.radarsense.app.ui.components.CollapsibleSection
import com.radarsense.app.ui.components.RadarCard
import com.radarsense.app.ui.components.InfoCard
import com.radarsense.app.ui.components.Value
import com.radarsense.app.ui.theme.RadarTheme

@Composable
fun ConnectScreen(
    state: StreamUiState,
    onServerUrlChange: (String) -> Unit,
    onUserChange: (String) -> Unit,
    onGestureChange: (String) -> Unit,
    onStart: () -> Unit,
    onStop: () -> Unit,
    modifier: Modifier = Modifier,
    /** The action mapping in use. It decides which command is shown next to each class. */
    mapping: Map<String, Action> = ActionDispatcher.DEFAULT_MAPPING,
) {
    val running = state.status != StreamStatus.Idle
    Column(
        modifier = modifier.verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        ScreenTitle("Connect")
        StatusCard(connectStatus(state.status))
        InfoCard("Replay source", Modifier.fillMaxWidth()) {
            Column(Modifier.padding(top = 8.dp), verticalArrangement = Arrangement.spacedBy(16.dp)) {
                OutlinedTextField(
                    value = state.serverUrl,
                    onValueChange = onServerUrlChange,
                    label = { Text("Server URL") },
                    singleLine = true,
                    enabled = !running,
                    modifier = Modifier.fillMaxWidth(),
                )
                ChoiceField(
                    label = "User",
                    selected = state.user,
                    choices = ReplayChoices.users,
                    onSelect = onUserChange,
                    supportingText = "The model trained on the training users, so use validation users for honest results.",
                    enabled = !running,
                    modifier = Modifier.fillMaxWidth(),
                )
                ChoiceField(
                    label = "Gesture",
                    selected = state.gesture,
                    choices = ReplayChoices.gestures,
                    onSelect = onGestureChange,
                    supportingText = "Background plays stretches with no gesture.",
                    enabled = !running,
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Button(onClick = onStart, modifier = Modifier.weight(1f).height(48.dp)) {
                Text(if (running) "Restart" else "Start")
            }
            OutlinedButton(onClick = onStop, enabled = running, modifier = Modifier.weight(1f).height(48.dp)) {
                Text("Stop")
            }
        }
        if (state.classes.isNotEmpty()) {
            RadarCard(Modifier.fillMaxWidth()) {
                Box(Modifier.padding(horizontal = 12.dp)) {
                    CollapsibleSection("Model classes", summary = "${state.classes.size} classes") {
                        Column(Modifier.padding(bottom = 12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            for (name in state.classes) {
                                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                                    Value(name, Modifier.weight(1f))
                                    Caption(LiveFormat.command(name, mapping))
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun StatusCard(status: ConnectStatus) {
    val dot = when (status.level) {
        StatusLevel.Idle -> MaterialTheme.colorScheme.outline
        StatusLevel.Busy -> RadarTheme.status.warning
        StatusLevel.Good -> RadarTheme.status.success
        StatusLevel.Problem -> MaterialTheme.colorScheme.error
    }
    InfoCard("Status", Modifier.fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            if (status.level == StatusLevel.Busy) {
                Spinner(size = 14.dp)
            } else {
                Box(Modifier.size(12.dp).background(dot, CircleShape))
            }
            Value(status.title)
        }
        status.detail?.let { Caption(it) }
    }
}

fun statusText(status: StreamStatus): String = when (status) {
    StreamStatus.Idle -> "stopped"
    StreamStatus.Connecting -> "connecting"
    StreamStatus.Streaming -> "streaming"
    is StreamStatus.Reconnecting -> "reconnecting (attempt ${status.attempt}): ${status.reason}"
    is StreamStatus.Failed -> "error: ${status.message}"
}
