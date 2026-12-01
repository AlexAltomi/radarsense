package com.radarsense.app.ui.settings

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.radarsense.app.data.settings.SettingsStore
import com.radarsense.app.domain.AppSettings
import com.radarsense.app.domain.ModelCardParser
import com.radarsense.app.domain.ModelCardResult
import com.radarsense.app.domain.ParsedSettings
import com.radarsense.app.domain.SettingsField
import com.radarsense.app.domain.SettingsValidation
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class SettingsUiState(
    val serverUrl: String = "",
    val threshold: String = "",
    val cooldownMs: String = "",
    /** One plain-text message per field that was refused. */
    val errors: Map<SettingsField, String> = emptyMap(),
    /** Shown after a save or a reset, or when saving failed. Null when there is nothing to say. */
    val message: String? = null,
    val modelCard: ModelCardResult = ModelCardResult.Unreadable("Reading the model card..."),
)

/**
 * The state of the Settings screen. The text fields hold what the user typed; only "Save" checks it and stores it,
 * so a half-typed number is never refused on the way. A new setting is used from the next stream, because the
 * stream view model reads the store when a stream starts.
 */
class SettingsViewModel(
    private val store: SettingsStore,
    /** Gives the text of model_card.json. May throw if the file cannot be read. Called off the main thread. */
    private val readModelCard: () -> String,
) : ViewModel() {
    private val _state = MutableStateFlow(SettingsUiState())
    val state: StateFlow<SettingsUiState> = _state.asStateFlow()

    init {
        viewModelScope.launch {
            showStored(store.current())
            val card = withContext(Dispatchers.IO) {
                try {
                    ModelCardParser.parse(readModelCard())
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    ModelCardResult.Unreadable("The model card could not be read.")
                }
            }
            _state.update { it.copy(modelCard = card) }
        }
    }

    fun onServerUrlChange(value: String) = _state.update { it.copy(serverUrl = value, message = null) }
    fun onThresholdChange(value: String) = _state.update { it.copy(threshold = value, message = null) }
    fun onCooldownChange(value: String) = _state.update { it.copy(cooldownMs = value, message = null) }

    fun save() {
        val current = _state.value
        when (val parsed = SettingsValidation.parse(current.serverUrl, current.threshold, current.cooldownMs)) {
            is ParsedSettings.Invalid -> _state.update {
                it.copy(errors = parsed.errors, message = "Nothing was saved. Fix the marked fields.")
            }
            is ParsedSettings.Valid -> viewModelScope.launch {
                val errors = try {
                    store.save(parsed.settings)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    _state.update { it.copy(message = "The settings could not be saved.") }
                    return@launch
                }
                if (errors.isEmpty()) {
                    showStored(parsed.settings, message = "Saved. The new values are used from the next stream.")
                } else {
                    _state.update { it.copy(errors = errors, message = "Nothing was saved. Fix the marked fields.") }
                }
            }
        }
    }

    fun resetToDefaults() {
        viewModelScope.launch {
            try {
                store.reset()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _state.update { it.copy(message = "The settings could not be reset.") }
                return@launch
            }
            showStored(AppSettings(), message = "Back to the defaults. They are used from the next stream.")
        }
    }

    private fun showStored(settings: AppSettings, message: String? = null) = _state.update {
        it.copy(
            serverUrl = settings.serverUrl,
            threshold = settings.confidenceThreshold.toString(),
            cooldownMs = settings.cooldownMs.toString(),
            errors = emptyMap(),
            message = message,
        )
    }
}
