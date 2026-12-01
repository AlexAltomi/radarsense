package com.radarsense.app.data.history

import com.radarsense.app.domain.GestureLog
import com.radarsense.app.domain.GestureRecord
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

/** The gesture history in the Room database. Room runs the queries off the main thread. */
class RoomGestureLog(private val dao: GestureEventDao) : GestureLog {
    override suspend fun add(record: GestureRecord) = dao.insert(
        GestureEvent(
            timeMs = record.timeMs,
            gesture = record.gesture,
            confidence = record.confidence,
            latencyMs = record.latencyMs,
            modelVersion = record.modelVersion,
            expected = record.expected,
        ),
    )

    override fun records(): Flow<List<GestureRecord>> = dao.all().map { events ->
        events.map {
            GestureRecord(it.timeMs, it.gesture, it.confidence, it.latencyMs, it.modelVersion, it.expected, it.id)
        }
    }

    override suspend fun clear() = dao.deleteAll()
}
