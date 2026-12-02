package com.radarsense.app.ui.history

import com.radarsense.app.ui.components.ScreenTitle
import com.radarsense.app.ui.components.LoadingRows
import com.radarsense.app.ui.components.EmptyState
import com.radarsense.app.R
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import com.radarsense.app.domain.GestureRecord
import com.radarsense.app.domain.HistoryFormat
import com.radarsense.app.ui.theme.RadarTheme
import java.time.ZoneId

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun HistoryScreen(
    state: HistoryUiState,
    onFilterChange: (String?) -> Unit,
    onClear: () -> Unit,
    modifier: Modifier = Modifier,
    /** Called by the button on the empty list. */
    onOpenConnect: () -> Unit = {},
    /** The moment used for "Today" and "Yesterday". Tests pass a fixed one. */
    nowMs: Long = System.currentTimeMillis(),
    zone: ZoneId = ZoneId.systemDefault(),
) {
    var confirmClear by rememberSaveable { mutableStateOf(false) }
    var openId by rememberSaveable { mutableStateOf<Long?>(null) }

    Column(modifier = modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        ScreenTitle("History")
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(summary(state), modifier = Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
            TextButton(onClick = { confirmClear = true }, enabled = state.total > 0) { Text("Clear all") }
        }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilterChip(
                selected = state.filter == null,
                onClick = { onFilterChange(null) },
                label = { Text("All ${state.total}") },
                border = FilterChipDefaults.filterChipBorder(
                    enabled = true,
                    selected = state.filter == null,
                    borderColor = RadarTheme.hairline,
                    selectedBorderColor = RadarTheme.hairline,
                ),
            )
            for (c in state.counts) {
                FilterChip(
                    selected = state.filter == c.gesture,
                    onClick = { onFilterChange(c.gesture) },
                    label = { Text("${c.title} · ${c.count}") },
                    border = FilterChipDefaults.filterChipBorder(
                        enabled = true,
                        selected = state.filter == c.gesture,
                        borderColor = RadarTheme.hairline,
                        selectedBorderColor = RadarTheme.hairline,
                    ),
                )
            }
        }
        state.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        if (state.loading) {
            LoadingRows(modifier = Modifier.padding(top = 8.dp))
        } else if (state.total == 0) {
            EmptyState(
                icon = R.drawable.ic_nav_history,
                message = "Nothing saved yet. Gestures that fire are kept here.",
                actionLabel = "Go to Connect",
                onAction = onOpenConnect,
                modifier = Modifier.padding(top = 24.dp),
            )
        } else {
            val groups = HistoryFormat.groupByDay(state.shown, nowMs, zone)
            LazyColumn {
                for (group in groups) {
                    item(key = "day-${group.label}") {
                        Text(
                            group.label,
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(top = 12.dp, bottom = 4.dp),
                        )
                    }
                    for (record in group.records) {
                        item(key = "row-${record.id}") {
                            HistoryRow(
                                record = record,
                                state = state,
                                zone = zone,
                                open = openId == record.id,
                                onToggle = { openId = if (openId == record.id) null else record.id },
                            )
                            HorizontalDivider(color = RadarTheme.hairline)
                        }
                    }
                }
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

private fun summary(state: HistoryUiState): String = when {
    state.loading -> "Loading"
    state.total == 0 -> "No gestures saved"
    state.unexpected == 0 -> "${state.total} saved"
    else -> "${state.total} saved · ${state.unexpected} not as expected"
}

@Composable
private fun HistoryRow(
    record: GestureRecord,
    state: HistoryUiState,
    zone: ZoneId,
    open: Boolean,
    onToggle: () -> Unit,
) {
    val unexpected = HistoryFormat.isUnexpected(record)
    Column(
        Modifier
            .fillMaxWidth()
            .clickable(role = Role.Button, onClickLabel = if (open) "Hide details" else "Show details", onClick = onToggle)
            .padding(vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(
                HistoryFormat.commandTitle(record.gesture, state.mapping),
                style = MaterialTheme.typography.titleMedium,
                modifier = Modifier.weight(1f),
            )
            Text(HistoryFormat.confidence(record.confidence), style = MaterialTheme.typography.titleMedium)
            Text(
                HistoryFormat.clock(record.timeMs, zone),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(start = 12.dp),
            )
        }
        if (unexpected) {
            Text(
                "Expected: ${HistoryFormat.expectedTitle(record.expected, state.mapping)}",
                style = MaterialTheme.typography.bodySmall,
                color = RadarTheme.status.warning,
            )
        }
        if (open) {
            Column(Modifier.padding(top = 6.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Detail("Date", HistoryFormat.fullDate(record.timeMs, zone))
                Detail("Label", record.gesture)
                Detail(
                    "Expected",
                    if (record.expected == record.gesture) "Same as fired"
                    else HistoryFormat.expectedTitle(record.expected, state.mapping),
                )
                Detail("Latency", HistoryFormat.latency(record.latencyMs))
                Detail("Model", record.modelVersion)
            }
        }
    }
}

@Composable
private fun Detail(name: String, value: String) {
    Row(Modifier.fillMaxWidth()) {
        Text(
            name,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.weight(0.3f),
        )
        Text(value, style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(0.7f))
    }
}
