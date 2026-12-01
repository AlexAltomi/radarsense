package com.radarsense.app.ui.history

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.radarsense.app.domain.GestureLog
import com.radarsense.app.domain.GestureRecord
import com.radarsense.app.domain.ModelClasses
import kotlin.coroutines.cancellation.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class HistoryUiState(
    /** The gesture shown, or null for all of them. */
    val filter: String? = null,
    /** The records that pass the filter, newest first. */
    val shown: List<GestureRecord> = emptyList(),
    /** Number of records saved, whatever the filter. */
    val total: Int = 0,
    /** Plain text for the screen when the history cannot be read or cleared. */
    val error: String? = null,
) {
    /** The gestures that can be chosen as a filter ("none" never fires). */
    val gestures: List<String> get() = ModelClasses.NAMES.drop(1)
}

class HistoryViewModel(private val log: GestureLog) : ViewModel() {
    private val _state = MutableStateFlow(HistoryUiState())
    val state: StateFlow<HistoryUiState> = _state.asStateFlow()

    private var all: List<GestureRecord> = emptyList()

    init {
        viewModelScope.launch {
            log.records()
                .catch { _state.update { it.copy(error = "The history could not be read.") } }
                .collect { records ->
                    all = records
                    _state.update { it.copy(shown = filtered(it.filter), total = records.size) }
                }
        }
    }

    fun setFilter(gesture: String?) = _state.update { it.copy(filter = gesture, shown = filtered(gesture)) }

    /** Deletes every record, also the ones hidden by the filter. */
    fun clear() {
        viewModelScope.launch {
            try {
                log.clear()
                _state.update { it.copy(error = null) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _state.update { it.copy(error = "The history could not be cleared.") }
            }
        }
    }

    private fun filtered(gesture: String?) = if (gesture == null) all else all.filter { it.gesture == gesture }
}
