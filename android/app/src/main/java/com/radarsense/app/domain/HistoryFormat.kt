package com.radarsense.app.domain

import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale

/** How many saved gestures triggered one command. [title] is the command, [gesture] the model's label for it. */
data class CommandCount(val gesture: String, val title: String, val count: Int)

/** The records of one calendar day, newest first, under the day's [label]. */
data class DayGroup(val label: String, val records: List<GestureRecord>)

/**
 * Everything the History screen says in words, as plain functions so that it can be tested without a screen.
 * The command shown for a gesture comes from the action mapping that is in use now, not from the moment the gesture
 * fired: change the mapping in Settings and the old rows show the new command.
 */
object HistoryFormat {
    const val UNKNOWN = "unknown"
    private const val NONE = "none"

    private val clock = DateTimeFormatter.ofPattern("HH:mm:ss", Locale.ENGLISH)
    private val fullDate = DateTimeFormatter.ofPattern("d MMM yyyy, HH:mm:ss", Locale.ENGLISH)
    private val shortDay = DateTimeFormatter.ofPattern("d MMM", Locale.ENGLISH)
    private val yearDay = DateTimeFormatter.ofPattern("d MMM yyyy", Locale.ENGLISH)

    /** The command that [gesture] triggers, or the gesture's own name when it triggers nothing. */
    fun commandTitle(gesture: String, mapping: Map<String, Action>): String =
        mapping[gesture]?.let { actionTitle(it) } ?: gesture

    /** What the replay had in the window, in words: no gesture, not known, or the command of that gesture. */
    fun expectedTitle(expected: String, mapping: Map<String, Action>): String = when (expected) {
        NONE -> "No gesture"
        UNKNOWN -> "Not known"
        else -> commandTitle(expected, mapping)
    }

    /** True when the replay is known to have had something other than the gesture that fired. */
    fun isUnexpected(record: GestureRecord): Boolean = record.expected != UNKNOWN && record.expected != record.gesture

    fun unexpectedCount(records: List<GestureRecord>): Int = records.count(::isUnexpected)

    /** One entry per gesture of the model, in model order, also the ones that never fired. */
    fun counts(
        records: List<GestureRecord>,
        mapping: Map<String, Action>,
        gestures: List<String> = ModelClasses.GESTURES,
    ): List<CommandCount> {
        val perGesture = records.groupingBy { it.gesture }.eachCount()
        return gestures.map { CommandCount(it, commandTitle(it, mapping), perGesture[it] ?: 0) }
    }

    /** "Today", "Yesterday", then the date; the year is added when it is not the current one. */
    fun dayLabel(timeMs: Long, nowMs: Long, zone: ZoneId): String {
        val day = Instant.ofEpochMilli(timeMs).atZone(zone).toLocalDate()
        val today = Instant.ofEpochMilli(nowMs).atZone(zone).toLocalDate()
        return when {
            day == today -> "Today"
            day == today.minusDays(1) -> "Yesterday"
            day.year == today.year -> day.format(shortDay)
            else -> day.format(yearDay)
        }
    }

    /** Groups newest-first records by day. The order of the records is kept. */
    fun groupByDay(records: List<GestureRecord>, nowMs: Long, zone: ZoneId): List<DayGroup> {
        val groups = mutableListOf<DayGroup>()
        for (record in records) {
            val label = dayLabel(record.timeMs, nowMs, zone)
            val last = groups.lastOrNull()
            if (last != null && last.label == label) {
                groups[groups.lastIndex] = last.copy(records = last.records + record)
            } else {
                groups += DayGroup(label, listOf(record))
            }
        }
        return groups
    }

    fun clock(timeMs: Long, zone: ZoneId): String = clock.format(Instant.ofEpochMilli(timeMs).atZone(zone))

    fun fullDate(timeMs: Long, zone: ZoneId): String = fullDate.format(Instant.ofEpochMilli(timeMs).atZone(zone))

    fun confidence(value: Float): String = "%.2f".format(Locale.ROOT, value.toDouble())

    fun latency(ms: Double): String = "%.0f ms".format(Locale.ROOT, ms)
}
