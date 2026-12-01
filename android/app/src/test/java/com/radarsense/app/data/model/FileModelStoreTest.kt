package com.radarsense.app.data.model

import com.radarsense.app.domain.ModelFiles
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class FileModelStoreTest {
    @get:Rule val temp = TemporaryFolder()

    private fun folder() = File(temp.root, "models")

    @Test
    fun nothingIsActiveAtFirst() {
        assertNull(FileModelStore(folder()).active())
    }

    @Test
    fun theLastActivatedModelSurvivesARestartAndOldFilesAreRemoved() {
        val store = FileModelStore(folder())
        store.activate(ModelFiles("v1", byteArrayOf(1), "{\"a\":1}"))
        store.activate(ModelFiles("v2", byteArrayOf(2, 3), "{\"a\":2}"))

        val active = FileModelStore(folder()).active()!!
        assertEquals("v2", active.version)
        assertEquals("{\"a\":2}", active.cardJson)
        assertTrue(byteArrayOf(2, 3).contentEquals(active.bytes))
        assertEquals(1, folder().listFiles()!!.count { it.name.endsWith(".tflite") })
    }

    @Test
    fun aDamagedModelFileIsNotUsed() {
        val store = FileModelStore(folder())
        store.activate(ModelFiles("v1", byteArrayOf(1, 2), "{}"))
        folder().listFiles()!!.first { it.name.endsWith(".tflite") }.writeBytes(byteArrayOf(9))

        assertNull(store.active())
    }
}
