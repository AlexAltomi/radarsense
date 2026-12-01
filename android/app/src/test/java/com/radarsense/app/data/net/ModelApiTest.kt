package com.radarsense.app.data.net

import java.io.IOException
import kotlinx.coroutines.runBlocking
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test

/** The server is replaced by an interceptor, so no network is used. */
class ModelApiTest {
    private val asked = mutableListOf<String>()

    private fun api(code: Int, body: String): ModelApi {
        val client = OkHttpClient.Builder().addInterceptor { chain ->
            asked += chain.request().url.toString()
            Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(code).message("m")
                .body(body.toResponseBody("application/json".toMediaType())).build()
        }.build()
        return ModelApi("http://server:8080", client)
    }

    @Test
    fun readsTheLatestModel() {
        val json = """{"version":"v2","sha256":"ab","size_bytes":5,"card":{"version":"v2"}}"""

        val latest = runBlocking { api(200, json).latest() }!!

        assertEquals("v2", latest.version)
        assertEquals("ab", latest.sha256)
        assertEquals(5L, latest.sizeBytes)
        assertEquals("""{"version":"v2"}""", latest.cardJson)
        assertEquals(listOf("http://server:8080/api/models/latest"), asked)
    }

    @Test
    fun noRegisteredModelIsNull() {
        assertNull(runBlocking { api(404, "{}").latest() })
    }

    @Test
    fun aServerErrorThrows() {
        assertThrows(IOException::class.java) { runBlocking { api(500, "").latest() } }
    }

    @Test
    fun downloadsTheFileOfAVersion() {
        val bytes = runBlocking { api(200, "abcde").download("v2", 5) }

        assertEquals("abcde", String(bytes))
        assertEquals(listOf("http://server:8080/api/models/v2/file"), asked)
    }

    @Test
    fun aLongerFileThanAnnouncedThrows() {
        assertThrows(IOException::class.java) { runBlocking { api(200, "abcdef").download("v2", 5) } }
    }
}
