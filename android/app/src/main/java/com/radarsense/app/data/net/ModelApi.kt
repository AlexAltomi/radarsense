package com.radarsense.app.data.net

import com.radarsense.app.domain.ModelRemote
import com.radarsense.app.domain.RemoteModel
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import org.json.JSONObject

/** The model registry of the RadarSense API. */
class ModelApi(
    baseUrl: String = DEFAULT_URL,
    private val client: OkHttpClient = OkHttpClient.Builder().callTimeout(30, TimeUnit.SECONDS).build(),
) : ModelRemote {
    private val models = baseUrl.toHttpUrl().newBuilder().addPathSegments("api/models").build()

    override suspend fun latest(): RemoteModel? = withContext(Dispatchers.IO) {
        get(models.newBuilder().addPathSegment("latest").build().toString()).use { response ->
            if (response.code == 404) return@withContext null
            val json = JSONObject(body(response).string())
            RemoteModel(
                version = json.getString("version"),
                sha256 = json.getString("sha256"),
                sizeBytes = json.getLong("size_bytes"),
                cardJson = json.getJSONObject("card").toString(),
            )
        }
    }

    override suspend fun download(version: String, maxBytes: Long): ByteArray = withContext(Dispatchers.IO) {
        val url = models.newBuilder().addPathSegment(version).addPathSegment("file").build().toString()
        get(url).use { response ->
            val input = body(response).byteStream()
            val out = ByteArrayOutputStream()
            val chunk = ByteArray(16 * 1024)
            while (true) {
                val n = input.read(chunk)
                if (n < 0) break
                if (out.size() + n > maxBytes) throw IOException("The server sent more than it announced.")
                out.write(chunk, 0, n)
            }
            out.toByteArray()
        }
    }

    private fun get(url: String): Response = client.newCall(Request.Builder().url(url).build()).execute()

    private fun body(response: Response) =
        response.body?.takeIf { response.isSuccessful } ?: throw IOException("The server answered ${response.code}.")

    companion object {
        /** The API on the computer that runs the emulator. */
        const val DEFAULT_URL = "http://10.0.2.2:8080"
    }
}
