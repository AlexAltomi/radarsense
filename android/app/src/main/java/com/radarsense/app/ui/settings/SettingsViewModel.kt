package com.radarsense.app.ui.settings

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.radarsense.app.data.settings.SettingsStore
import com.radarsense.app.domain.Action
import com.radarsense.app.domain.ActionDispatcher
import com.radarsense.app.domain.AppSettings
import com.radarsense.app.domain.ModelCardParser
import com.radarsense.app.domain.ModelCardResult
import com.radarsense.app.domain.ModelUpdater
import com.radarsense.app.domain.UpdateResult
import com.radarsense.app.domain.ParsedSettings
import com.radarsense.app.domain.SettingsField
import com.radarsense.app.domain.SettingsValidation
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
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
    /** What each gesture does, as chosen on the screen. A gesture that is not in the map does nothing. */
    val actionMapping: Map<String, Action> = ActionDispatcher.DEFAULT_MAPPING,
    /** One plain-text message per field that was refused. */
    val errors: Map<SettingsField, String> = emptyMap(),
    /** Shown after a save or a reset, or when saving failed. Null when there is nothing to say. */
    val message: String? = null,
    val modelCard: ModelCardResult = ModelCardResult.Unreadable("Reading the model card..."),
    val checkingForUpdate: Boolean = false,
    /** What the last "Check for model update" did. Null before the first one. */
    val updateMessage: String? = null,
)

/**
 * The state of the Settings screen. The text fields hold what the user typed; only "Save" checks it and stores it,
 * so a half-typed number is never refused on the way. A new setting is used from the next stream, because the
 * stream view model reads the store when a stream starts.
 */
class SettingsViewModel(
    private val store: SettingsStore,
    /** Gives the card of the model in use. May throw if it cannot be read. Called off the main thread. */
    private val readModelCard: () -> String,
    private val updater: ModelUpdater? = null,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
) : ViewModel() {
    private val _state = MutableStateFlow(SettingsUiState())
    val state: StateFlow<SettingsUiState> = _state.asStateFlow()

    init {
        viewModelScope.launch {
            showStored(store.current())
            showModelCard()
        }
    }

    private suspend fun showModelCard() {
        val card = withContext(ioDispatcher) {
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

    /** Asks the server for a newer model. A second tap while it runs does nothing. */
    fun checkForUpdate() {
        val updater = updater ?: return
        if (_state.value.checkingForUpdate) return
        _state.update { it.copy(checkingForUpdate = true, updateMessage = "Checking...") }
        viewModelScope.launch {
            val message = when (val result = withContext(ioDispatcher) { updater.update() }) {
                is UpdateResult.Updated -> "Downloaded ${result.version}. It is used from the next stream."
                is UpdateResult.UpToDate -> "${result.version} is already the newest model."
                UpdateResult.NoModelOnServer -> "The server has no model yet."
                is UpdateResult.Failed -> "Not updated, the old model stays. ${result.reason}"
            }
            showModelCard()
            _state.update { it.copy(checkingForUpdate = false, updateMessage = message) }
        }
    }

    fun onServerUrlChange(value: String) = _state.update { it.copy(serverUrl = value, message = null) }
    fun onThresholdChange(value: String) = _state.update { it.copy(threshold = value, message = null) }
    fun onCooldownChange(value: String) = _state.update { it.copy(cooldownMs = value, message = null) }

    /** Chooses what a gesture does; null means nothing. Like the text fields, it is stored by "Save". */
    fun onActionChange(gesture: String, action: Action?) = _state.update {
        val mapping = if (action == null) it.actionMapping - gesture else it.actionMapping + (gesture to action)
        it.copy(actionMapping = mapping, message = null)
    }

    fun save() {
        val current = _state.value
        when (val parsed = SettingsValidation.parse(current.serverUrl, current.threshold, current.cooldownMs)) {
            is ParsedSettings.Invalid -> _state.update {
                it.copy(errors = parsed.errors, message = "Nothing was saved. Fix the marked fields.")
            }
            is ParsedSettings.Valid -> viewModelScope.launch {
                // The parsed text fields carry the default mapping, so the chosen one has to be put back in.
                val settings = parsed.settings.copy(actionMapping = current.actionMapping)
                val errors = try {
                    store.save(settings)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    _state.update { it.copy(message = "The settings could not be saved.") }
                    return@launch
                }
                if (errors.isEmpty()) {
                    showStored(settings, message = "Saved. The new values are used from the next stream.")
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
            actionMapping = settings.actionMapping,
            errors = emptyMap(),
            message = message,
        )
    }
}
