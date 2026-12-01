package com.radarsense.app.domain

import kotlinx.coroutines.flow.Flow

/** One fired gesture, as it is kept in the history. */
data class GestureRecord(
    /** Wall-clock time of the fire, in milliseconds since 1970. */
    val timeMs: Long,
    /** Class name of the gesture that fired (neutral model-card name). */
    val gesture: String,
    /** Softmax probability of the prediction that made it fire, 0..1. */
    val confidence: Float,
    /** Time from the arrival of the window-completing frame to the fire. */
    val latencyMs: Double,
    /** Version from the model card, so every row can be traced to a model. */
    val modelVersion: String,
    /** Gesture label found in the 32 frames of the window that fired, "none" if there was none, or "unknown". */
    val expected: String,
    /** Database row number. 0 for a record that is not saved yet. */
    val id: Long = 0,
)

/** Keeps the gesture history. The app uses a database; tests use a list in memory. */
interface GestureLog {
    suspend fun add(record: GestureRecord)

    /** All records, newest first. A new list is sent after every change. */
    fun records(): Flow<List<GestureRecord>>

    suspend fun clear()
}

/** Keeps nothing. The default where no history is wanted. */
object NoGestureLog : GestureLog {
    override suspend fun add(record: GestureRecord) = Unit
    override fun records(): Flow<List<GestureRecord>> = kotlinx.coroutines.flow.flowOf(emptyList())
    override suspend fun clear() = Unit
}
