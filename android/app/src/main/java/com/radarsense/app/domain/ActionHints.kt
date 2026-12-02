package com.radarsense.app.domain

/** Words that tell the user which gesture triggers an action, from the mapping in use. */
object ActionHints {
    /** "Triggered by label3", "Triggered by label3 or label7", or "No gesture assigned". */
    fun trigger(action: Action, mapping: Map<String, Action>): String {
        val gestures = mapping.filterValues { it == action }.keys.sorted()
        return if (gestures.isEmpty()) "No gesture assigned" else "Triggered by ${gestures.joinToString(" or ")}"
    }
}
