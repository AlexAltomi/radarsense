package com.radarsense.app.ui.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.radarsense.app.domain.Action
import com.radarsense.app.domain.ModelCardResult
import com.radarsense.app.domain.ModelClasses
import com.radarsense.app.domain.SettingsField
import com.radarsense.app.domain.SettingsLimits
import java.util.Locale

internal const val DATASET_CREDIT =
    "Radar recordings: Frame-Labeled 60 GHz FMCW Radar Gesture Dataset by Seifi, Sukianto and Carbonelli " +
        "(Infineon and partners), 2025, licensed under CC BY 4.0, DOI 10.5281/zenodo.15178095. " +
        "The recordings were processed for this project."

@Composable
fun SettingsScreen(
    state: SettingsUiState,
    onServerUrlChange: (String) -> Unit,
    onThresholdChange: (String) -> Unit,
    onCooldownChange: (String) -> Unit,
    onActionChange: (String, Action?) -> Unit,
    onSave: () -> Unit,
    onReset: () -> Unit,
    onCheckForUpdate: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier.padding(16.dp).verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text("Settings", style = MaterialTheme.typography.titleLarge)
        Text("Changes are used from the next stream. A stream that is running keeps its old values.")

        OutlinedTextField(
            value = state.serverUrl,
            onValueChange = onServerUrlChange,
            label = { Text("Server URL") },
            isError = SettingsField.ServerUrl in state.errors,
            supportingText = { state.errors[SettingsField.ServerUrl]?.let { Text(it) } },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
        OutlinedTextField(
            value = state.threshold,
            onValueChange = onThresholdChange,
            label = { Text("Confidence threshold") },
            isError = SettingsField.Threshold in state.errors,
            supportingText = {
                Text(
                    state.errors[SettingsField.Threshold]
                        ?: "From ${SettingsLimits.MIN_THRESHOLD} to ${SettingsLimits.MAX_THRESHOLD}",
                )
            },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
        OutlinedTextField(
            value = state.cooldownMs,
            onValueChange = onCooldownChange,
            label = { Text("Cooldown (ms)") },
            isError = SettingsField.Cooldown in state.errors,
            supportingText = {
                Text(
                    state.errors[SettingsField.Cooldown]
                        ?: "From ${SettingsLimits.MIN_COOLDOWN_MS} to ${SettingsLimits.MAX_COOLDOWN_MS}",
                )
            },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
        Text("Gesture actions", style = MaterialTheme.typography.titleMedium)
        for (gesture in ModelClasses.GESTURES) {
            ActionPicker(gesture, state.actionMapping[gesture]) { onActionChange(gesture, it) }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Button(onClick = onSave) { Text("Save") }
            OutlinedButton(onClick = onReset) { Text("Reset to defaults") }
        }
        state.message?.let { Text(it) }

        HorizontalDivider()
        Text("Model", style = MaterialTheme.typography.titleMedium)
        when (val card = state.modelCard) {
            is ModelCardResult.Ok -> {
                Text("Name: ${card.info.name}")
                Text("Version: ${card.info.version}")
                Text("Classes, in output order: ${card.info.classes.joinToString()}")
                Text("Validation macro-F1: ${"%.3f".format(Locale.ROOT, card.info.validationMacroF1)}")
            }
            is ModelCardResult.Unreadable -> Text(card.message)
        }
        OutlinedButton(onClick = onCheckForUpdate, enabled = !state.checkingForUpdate) {
            Text("Check for model update")
        }
        state.updateMessage?.let { Text(it) }

        HorizontalDivider()
        Text("About", style = MaterialTheme.typography.titleMedium)
        Text(DATASET_CREDIT)
    }
}

/** One gesture and the dropdown that chooses what it does. */
@Composable
private fun ActionPicker(gesture: String, action: Action?, onPick: (Action?) -> Unit) {
    var open by remember { mutableStateOf(false) }
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(gesture)
        Box {
            OutlinedButton(onClick = { open = true }) { Text(actionTitle(action)) }
            DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
                for (choice in Action.entries + null) {
                    DropdownMenuItem(
                        text = { Text(actionTitle(choice)) },
                        onClick = {
                            open = false
                            onPick(choice)
                        },
                    )
                }
            }
        }
    }
}

private fun actionTitle(action: Action?): String = when (action) {
    Action.PreviousSlide -> "Previous slide"
    Action.NextSlide -> "Next slide"
    Action.PlayPause -> "Play / pause"
    Action.LightsOff -> "Lights off"
    Action.LightsOn -> "Lights on"
    null -> "Nothing"
}
