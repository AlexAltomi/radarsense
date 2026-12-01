package com.radarsense.app.domain

import java.io.IOException
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelUpdaterTest {
    private val oldBytes = byteArrayOf(1, 2, 3)
    private val newBytes = byteArrayOf(4, 5, 6, 7)

    private fun card(version: String, classes: List<String> = ModelClasses.NAMES): String = JSONObject()
        .put("model", "cnn-v1").put("version", version).put("classes", JSONArray(classes))
        .put("validation", JSONObject().put("models", JSONObject().put("fp32", JSONObject().put("macro_f1", 0.9))))
        .toString()

    private fun remoteModel(
        version: String = "v2",
        sha256: String = sha256Hex(newBytes),
        size: Long = newBytes.size.toLong(),
        card: String = card(version),
    ) = RemoteModel(version, sha256, size, card)

    private class FakeRemote(
        var latest: RemoteModel?,
        var file: ByteArray = ByteArray(0),
        var failure: Exception? = null,
    ) : ModelRemote {
        var downloads = 0
        override suspend fun latest(): RemoteModel? = failure?.let { throw it } ?: latest
        override suspend fun download(version: String, maxBytes: Long): ByteArray {
            downloads++
            return file
        }
    }

    private class FakeStore : ModelStore {
        var model: ModelFiles? = null
        override fun active() = model
        override fun activate(model: ModelFiles) {
            this.model = model
        }
    }

    private val store = FakeStore()

    private fun run(remote: FakeRemote, loadCheck: (ByteArray) -> Unit = {}): UpdateResult {
        val updater = ModelUpdater(
            remote, store, { store.model ?: ModelFiles("v1", oldBytes, card("v1")) }, loadCheck,
        )
        return runBlocking { updater.update() }
    }

    private fun assertRefused(result: UpdateResult) {
        assertTrue("expected a failure, got $result", result is UpdateResult.Failed)
        assertEquals("the old model must stay", null, store.model)
    }

    @Test
    fun aNewerModelBecomesTheOneInUse() {
        assertEquals(UpdateResult.Updated("v2"), run(FakeRemote(remoteModel(), newBytes)))
        assertEquals("v2", store.model!!.version)
        assertTrue(newBytes.contentEquals(store.model!!.bytes))
    }

    @Test
    fun theSameModelIsNotDownloadedAgain() {
        val remote = FakeRemote(remoteModel("v1", sha256Hex(oldBytes), 3))

        assertEquals(UpdateResult.UpToDate("v1"), run(remote))
        assertEquals(0, remote.downloads)
    }

    @Test
    fun anEmptyServerChangesNothing() {
        assertEquals(UpdateResult.NoModelOnServer, run(FakeRemote(null)))
        assertEquals(null, store.model)
    }

    @Test
    fun aWrongHashIsRefused() {
        assertRefused(run(FakeRemote(remoteModel(), byteArrayOf(9, 9, 9, 9))))
    }

    @Test
    fun aModelThatDoesNotLoadIsRefused() {
        assertRefused(run(FakeRemote(remoteModel(), newBytes)) { throw IllegalArgumentException("bad shape") })
    }

    @Test
    fun otherClassesOrAnotherVersionInTheCardAreRefusedBeforeDownloading() {
        for (bad in listOf(card("v2", ModelClasses.NAMES.reversed()), card("v3"), "{}")) {
            val remote = FakeRemote(remoteModel(card = bad), newBytes)
            assertRefused(run(remote))
            assertEquals(0, remote.downloads)
        }
    }

    @Test
    fun aTooLargeModelIsRefusedBeforeDownloading() {
        val remote = FakeRemote(remoteModel(size = ModelUpdater.MAX_MODEL_BYTES + 1), newBytes)

        assertRefused(run(remote))
        assertEquals(0, remote.downloads)
    }

    @Test
    fun anUnreachableServerIsReportedNotThrown() {
        val result = run(FakeRemote(null, failure = IOException("Connection refused")))

        assertEquals(UpdateResult.Failed("Connection refused"), result)
    }
}
