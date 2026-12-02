package com.radarsense.app.ui.settings

import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.Spacer
import com.radarsense.app.ui.components.Spinner
import com.radarsense.app.ui.components.ScreenTitle
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.radarsense.app.domain.Action
import com.radarsense.app.domain.Choice
import com.radarsense.app.domain.ModelCardResult
import com.radarsense.app.domain.ModelClasses
import com.radarsense.app.domain.SettingsField
import com.radarsense.app.domain.SettingsLimits
import com.radarsense.app.domain.actionTitle
import com.radarsense.app.ui.components.Caption
import com.radarsense.app.ui.components.ChoiceField
import com.radarsense.app.ui.components.InfoCard
import com.radarsense.app.ui.components.RadarCard
import com.radarsense.app.ui.theme.Edges
import com.radarsense.app.ui.theme.Radii
import com.radarsense.app.ui.components.CollapsibleSection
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
        modifier = modifier.padding(Edges.ScreenPadding).verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        ScreenTitle("Settings")
        Caption("Changes are used from the next stream. A stream that is running keeps its old values.")

        InfoCard("Connection", Modifier.fillMaxWidth()) {
            OutlinedTextField(
                value = state.serverUrl,
                onValueChange = onServerUrlChange,
                label = { Text("Server URL") },
                isError = SettingsField.ServerUrl in state.errors,
                supportingText = state.errors[SettingsField.ServerUrl]?.let { message -> { Text(message) } },
                singleLine = true,
                shape = FIELD_SHAPE,
                modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
            )
        }

        InfoCard("Detection", Modifier.fillMaxWidth()) {
            Column(Modifier.padding(top = 4.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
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
                    shape = FIELD_SHAPE,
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
                    shape = FIELD_SHAPE,
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }

        InfoCard("Gesture actions", Modifier.fillMaxWidth()) {
            Column(Modifier.padding(top = 4.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                for (gesture in ModelClasses.GESTURES) {
                    ActionPicker(gesture, state.actionMapping[gesture]) { onActionChange(gesture, it) }
                }
            }
        }

        Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.fillMaxWidth()) {
            Button(onClick = onSave, modifier = Modifier.weight(1f).height(48.dp)) { Text("Save") }
            OutlinedButton(onClick = onReset, modifier = Modifier.weight(1f).height(48.dp)) { Text("Reset to defaults") }
        }
        state.message?.let { Caption(it) }

        RadarCard(Modifier.fillMaxWidth()) {
            Box(Modifier.padding(horizontal = Radii.CardPadding)) {
                CollapsibleSection(
                    title = "Model",
                    summary = when (val card = state.modelCard) {
                        is ModelCardResult.Ok -> card.info.version
                        is ModelCardResult.Unreadable -> "Not available"
                    },
                ) {
                    Column(Modifier.padding(bottom = Radii.CardPadding), verticalArrangement = Arrangement.spacedBy(8.dp)) {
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
                            if (state.checkingForUpdate) {
                                Spinner()
                                Spacer(Modifier.width(8.dp))
                            }
                            Text("Check for model update")
                        }
                        state.updateMessage?.let { Text(it) }
                    }
                }
            }
        }

        RadarCard(Modifier.fillMaxWidth()) {
            Box(Modifier.padding(horizontal = Radii.CardPadding)) {
                CollapsibleSection(title = "About", summary = "Dataset credit · CC BY 4.0") {
                    Box(Modifier.padding(bottom = Radii.CardPadding)) { Text(DATASET_CREDIT) }
                }
            }
        }
    }
}

/** The text fields sit inside a card, so their corners follow the card's (see [Radii]). */
private val FIELD_SHAPE = RoundedCornerShape(Radii.InsideCard)

/** One gesture and the dropdown that chooses what it does. */
@Composable
private fun ActionPicker(gesture: String, action: Action?, onPick: (Action?) -> Unit) {
    ChoiceField(
        label = gesture,
        selected = action,
        choices = ACTION_CHOICES,
        onSelect = onPick,
        modifier = Modifier.fillMaxWidth(),
    )
}

private val ACTION_CHOICES: List<Choice<Action?>> = (Action.entries + null).map { Choice(it, actionTitle(it)) }
