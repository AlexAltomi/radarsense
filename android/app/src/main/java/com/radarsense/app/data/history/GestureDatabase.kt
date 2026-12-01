package com.radarsense.app.data.history

import android.content.Context
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.Insert
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import kotlinx.coroutines.flow.Flow

/** One row of the history table. The fields are described in GestureRecord. */
@Entity(tableName = "gesture_events")
data class GestureEvent(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val timeMs: Long,
    val gesture: String,
    val confidence: Float,
    val latencyMs: Double,
    val modelVersion: String,
    val expected: String,
)

@Dao
interface GestureEventDao {
    @Insert
    suspend fun insert(event: GestureEvent)

    @Query("SELECT * FROM gesture_events ORDER BY timeMs DESC, id DESC")
    fun all(): Flow<List<GestureEvent>>

    @Query("DELETE FROM gesture_events")
    suspend fun deleteAll()
}

@Database(entities = [GestureEvent::class], version = 1, exportSchema = false)
abstract class GestureDatabase : RoomDatabase() {
    abstract fun events(): GestureEventDao

    companion object {
        @Volatile private var instance: GestureDatabase? = null

        /** The one database of the app. */
        fun get(context: Context): GestureDatabase = instance ?: synchronized(this) {
            instance ?: Room.databaseBuilder(context.applicationContext, GestureDatabase::class.java, "history.db")
                .build()
                .also { instance = it }
        }
    }
}
