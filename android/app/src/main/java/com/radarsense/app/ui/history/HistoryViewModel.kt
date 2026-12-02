package com.radarsense.app.ui.history

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.radarsense.app.domain.Action
import com.radarsense.app.domain.ActionDispatcher
import com.radarsense.app.domain.CommandCount
import com.radarsense.app.domain.GestureLog
import com.radarsense.app.domain.GestureRecord
import com.radarsense.app.domain.HistoryFormat
import com.radarsense.app.domain.ModelClasses
import kotlin.coroutines.cancellation.CancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.flowOf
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
    /** The action mapping in use. It decides which command is shown for a gesture. */
    val mapping: Map<String, Action> = ActionDispatcher.DEFAULT_MAPPING,
    /** One entry per gesture with the number of saved records, whatever the filter. */
    val counts: List<CommandCount> = emptyList(),
    /** Saved records whose expected gesture is known and differs from the one that fired. */
    val unexpected: Int = 0,
    /** True until the database has answered once, so the screen shows placeholders and not a false "nothing saved". */
    val loading: Boolean = false,
) {
    /** The gestures that can be chosen as a filter ("none" never fires). */
    val gestures: List<String> get() = ModelClasses.NAMES.drop(1)

    companion object {
        /** The state for [all] records (newest first) with [filter] applied. */
        fun from(all: List<GestureRecord>, filter: String?, mapping: Map<String, Action>, error: String? = null) =
            HistoryUiState(
                filter = filter,
                shown = if (filter == null) all else all.filter { it.gesture == filter },
                total = all.size,
                error = error,
                mapping = mapping,
                counts = HistoryFormat.counts(all, mapping),
                unexpected = HistoryFormat.unexpectedCount(all),
            )
    }
}

class HistoryViewModel(
    private val log: GestureLog,
    /** The action mapping in use. Each change updates the commands shown. */
    mapping: Flow<Map<String, Action>> = flowOf(ActionDispatcher.DEFAULT_MAPPING),
) : ViewModel() {
    private val _state = MutableStateFlow(HistoryUiState(loading = true))
    val state: StateFlow<HistoryUiState> = _state.asStateFlow()

    private var all: List<GestureRecord> = emptyList()
    private var loaded = false
    private var currentMapping: Map<String, Action> = ActionDispatcher.DEFAULT_MAPPING

    init {
        viewModelScope.launch {
            log.records()
                .catch {
                    loaded = true
                    _state.update { it.copy(error = "The history could not be read.", loading = false) }
                }
                .collect { records ->
                    all = records
                    loaded = true
                    refresh()
                }
        }
        viewModelScope.launch {
            mapping.collect {
                currentMapping = it
                refresh()
            }
        }
    }

    private fun refresh() = _state.update { HistoryUiState.from(all, it.filter, currentMapping, it.error).copy(loading = !loaded) }

    fun setFilter(gesture: String?) =
        _state.update { HistoryUiState.from(all, gesture, currentMapping, it.error).copy(loading = !loaded) }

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
}
