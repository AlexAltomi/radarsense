package com.radarsense.app.ui.history

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.radarsense.app.domain.GestureRecord
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun HistoryScreen(
    state: HistoryUiState,
    onFilterChange: (String?) -> Unit,
    onClear: () -> Unit,
    modifier: Modifier = Modifier,
) {
    var confirmClear by rememberSaveable { mutableStateOf(false) }
    val timeFormat = remember { SimpleDateFormat("d MMM HH:mm:ss", Locale.ENGLISH) }

    Column(modifier = modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("History", style = MaterialTheme.typography.titleLarge)
        Row(
            Modifier.horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            FilterChip(selected = state.filter == null, onClick = { onFilterChange(null) }, label = { Text("All") })
            for (gesture in state.gestures) {
                FilterChip(
                    selected = state.filter == gesture,
                    onClick = { onFilterChange(gesture) },
                    label = { Text(gesture) },
                )
            }
        }
        Text("${state.shown.size} of ${state.total} saved gestures")
        OutlinedButton(onClick = { confirmClear = true }, enabled = state.total > 0) { Text("Clear all") }
        state.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        LazyColumn {
            items(state.shown, key = { it.id }) { record ->
                HistoryRow(record, timeFormat.format(Date(record.timeMs)))
                HorizontalDivider()
            }
        }
    }

    if (confirmClear) {
        AlertDialog(
            onDismissRequest = { confirmClear = false },
            title = { Text("Clear the history?") },
            text = { Text("All ${state.total} saved gestures are deleted. This cannot be undone.") },
            confirmButton = {
                TextButton(onClick = {
                    confirmClear = false
                    onClear()
                }) { Text("Clear all") }
            },
            dismissButton = { TextButton(onClick = { confirmClear = false }) { Text("Cancel") } },
        )
    }
}

@Composable
private fun HistoryRow(record: GestureRecord, time: String) {
    Column(Modifier.padding(vertical = 8.dp)) {
        Text("${record.gesture} (expected ${record.expected})", style = MaterialTheme.typography.titleMedium)
        Text(
            "$time · confidence ${"%.2f".format(Locale.ROOT, record.confidence)} · " +
                "${"%.0f".format(Locale.ROOT, record.latencyMs)} ms · ${record.modelVersion}",
        )
    }
}
