package com.radarsense.app.domain

import java.util.Locale

/** The words of the Live screen, as plain functions so that they can be tested without a screen. */
object LiveFormat {
    private const val NOTHING = "-"
    private const val NONE = "none"

    /** The command that [gesture] triggers. "-" means nothing yet; "none" means the model saw no gesture. */
    fun command(gesture: String, mapping: Map<String, Action>): String = when (gesture) {
        NOTHING -> "None yet"
        NONE -> "No gesture"
        else -> HistoryFormat.commandTitle(gesture, mapping)
    }

    /** How fast the last fire came after the window was complete. Empty when that is not known. */
    fun firedDetail(fired: String, latencyMs: Double?): String = when {
        fired == NOTHING -> "Waiting for a gesture"
        latencyMs == null -> ""
        else -> "Reacted in ${HistoryFormat.latency(latencyMs)}"
    }

    fun expectedTitle(expected: String, mapping: Map<String, Action>): String =
        if (expected == NOTHING) "Waiting" else HistoryFormat.expectedTitle(expected, mapping)

    /**
     * One word about the expected gesture next to the one that fired. It compares only when the replay has a gesture:
     * with "none" the last fired gesture is simply older than the window, and comparing would only confuse.
     */
    fun expectedNote(expected: String, fired: String): String = when (expected) {
        NOTHING -> "Start a stream"
        NONE -> "Nothing to match"
        HistoryFormat.UNKNOWN -> "No label available"
        fired -> "Matches"
        else -> "Differs"
    }

    fun percent(confidence: Float): String = "%.0f%%".format(Locale.ROOT, confidence * 100)

    fun windows(classified: Long, dropped: Long): String =
        "$classified ${if (classified == 1L) "window" else "windows"} checked · $dropped skipped (busy)"

    fun status(text: String): String = text.replaceFirstChar { it.uppercase() }

    private const val JUST_NOW_MS = 3_000L
    private const val STALE_MS = 5_000L

    /** How long ago the last gesture fired: "Just now", "12 s ago", "2 min ago". Empty when nothing fired yet. */
    fun firedAge(firedAtMs: Long?, nowMs: Long): String {
        if (firedAtMs == null) return ""
        val ageMs = nowMs - firedAtMs
        return when {
            ageMs < JUST_NOW_MS -> "Just now"
            ageMs < 60_000L -> "${ageMs / 1_000} s ago"
            else -> "${ageMs / 60_000} min ago"
        }
    }

    /** True when the last fire is old enough that the card should look quiet. */
    fun isStale(firedAtMs: Long?, nowMs: Long): Boolean = firedAtMs != null && nowMs - firedAtMs >= STALE_MS
}
