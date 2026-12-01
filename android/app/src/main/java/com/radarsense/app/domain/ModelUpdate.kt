package com.radarsense.app.domain

import java.security.MessageDigest
import kotlinx.coroutines.CancellationException

/** What the server says about its newest model. */
data class RemoteModel(val version: String, val sha256: String, val sizeBytes: Long, val cardJson: String)

/** A model that the app can run: the file's bytes and its model card. */
class ModelFiles(val version: String, val bytes: ByteArray, val cardJson: String)

/** The model registry on the server. Both calls throw an exception when the server cannot be used. */
interface ModelRemote {
    /** The newest registered model, or null if none is registered. */
    suspend fun latest(): RemoteModel?

    /** The file of [version]. Fails if it is longer than [maxBytes]. */
    suspend fun download(version: String, maxBytes: Long): ByteArray
}

/** Where a downloaded model is kept. Without one the app uses the model it was installed with. */
interface ModelStore {
    /** The downloaded model in use, or null if there is none or it is damaged. */
    fun active(): ModelFiles?

    /** Makes [model] the one in use. If this throws, the old model stays in use. */
    fun activate(model: ModelFiles)
}

sealed interface UpdateResult {
    data class Updated(val version: String) : UpdateResult
    data class UpToDate(val version: String) : UpdateResult
    data object NoModelOnServer : UpdateResult
    data class Failed(val reason: String) : UpdateResult
}

fun sha256Hex(bytes: ByteArray): String =
    MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it.toInt() and 0xFF) }

/**
 * Fetches the newest model from the server. It becomes the model in use only if every check passes: the card fits
 * this app, the size and SHA-256 match, and the model loads. Otherwise nothing changes.
 *
 * Blocking work inside: call it off the main thread. Never throws, except when it is cancelled.
 */
class ModelUpdater(
    private val remote: ModelRemote,
    private val store: ModelStore,
    /** The model in use now. */
    private val current: () -> ModelFiles,
    /** Loads and runs the model once. Throws if the app cannot use it. */
    private val loadCheck: (ByteArray) -> Unit,
) {
    suspend fun update(): UpdateResult = try {
        fetch()
    } catch (e: CancellationException) {
        throw e
    } catch (e: Exception) {
        UpdateResult.Failed(e.message ?: e::class.java.simpleName)
    }

    private suspend fun fetch(): UpdateResult {
        val latest = remote.latest() ?: return UpdateResult.NoModelOnServer
        val inUse = current()
        if (latest.version == inUse.version && latest.sha256.equals(sha256Hex(inUse.bytes), ignoreCase = true)) {
            return UpdateResult.UpToDate(inUse.version)
        }
        if (latest.sizeBytes !in 1..MAX_MODEL_BYTES) return UpdateResult.Failed("The model size is not acceptable.")
        checkCard(latest)?.let { return UpdateResult.Failed(it) }

        val bytes = remote.download(latest.version, latest.sizeBytes)
        if (bytes.size.toLong() != latest.sizeBytes || !latest.sha256.equals(sha256Hex(bytes), ignoreCase = true)) {
            return UpdateResult.Failed("The download is damaged: its size or SHA-256 does not match.")
        }
        try {
            loadCheck(bytes)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            // Throwable: the model runtime can fail with an Error, not only with an Exception.
            return UpdateResult.Failed("The app cannot load this model: ${e.message}")
        }
        store.activate(ModelFiles(latest.version, bytes, latest.cardJson))
        return UpdateResult.Updated(latest.version)
    }

    /** Returns why the card does not fit this app, or null if it fits. */
    private fun checkCard(latest: RemoteModel): String? {
        val card = when (val parsed = ModelCardParser.parse(latest.cardJson)) {
            is ModelCardResult.Unreadable -> return parsed.message
            is ModelCardResult.Ok -> parsed.info
        }
        if (card.version != latest.version) return "The model card names another version."
        // The actions are mapped by position, so another class list would drive the wrong actions.
        if (card.classes != ModelClasses.NAMES) return "The model has other classes than this app."
        return null
    }

    companion object {
        const val MAX_MODEL_BYTES = 20L * 1024 * 1024
    }
}
