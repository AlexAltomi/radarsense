package com.radarsense.app.data.model

import com.radarsense.app.domain.ModelFiles
import com.radarsense.app.domain.ModelStore
import com.radarsense.app.domain.sha256Hex
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import org.json.JSONObject

/**
 * Keeps the downloaded model in [folder]: the model file, named after its SHA-256, and `active.json`, which points to
 * it. `active.json` is replaced in one step, so an interrupted update leaves the old model in use.
 */
class FileModelStore(private val folder: File) : ModelStore {
    private val pointer get() = File(folder, "active.json")

    @Synchronized
    override fun active(): ModelFiles? = try {
        val json = JSONObject(pointer.readText())
        val digest = json.getString("sha256")
        val bytes = File(folder, "$digest.tflite").readBytes()
        if (sha256Hex(bytes) != digest) null
        else ModelFiles(json.getString("version"), bytes, json.getString("card"))
    } catch (e: Exception) {
        null // nothing downloaded yet, or the files are damaged
    }

    @Synchronized
    override fun activate(model: ModelFiles) {
        folder.mkdirs()
        val digest = sha256Hex(model.bytes)
        write(File(folder, "$digest.tflite"), model.bytes)
        val json = JSONObject().put("version", model.version).put("sha256", digest).put("card", model.cardJson)
        write(pointer, json.toString().toByteArray())
        // Older model files are not needed any more.
        folder.listFiles()?.filter { it.name.endsWith(".tflite") && it.name != "$digest.tflite" }
            ?.forEach { it.delete() }
    }

    private fun write(target: File, bytes: ByteArray) {
        val part = File(folder, "${target.name}.part")
        part.writeBytes(bytes)
        Files.move(part.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
    }
}
