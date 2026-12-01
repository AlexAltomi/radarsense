package com.radarsense.app.data.net

import com.radarsense.app.domain.MetricsReport
import com.radarsense.app.domain.MetricsSummary
import java.io.IOException
import kotlinx.coroutines.runBlocking
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import okio.Buffer
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

/** The server is replaced by an interceptor, so no network is used. */
class MetricsApiTest {
    private val sent = mutableListOf<Request>()
    private val report = MetricsReport("Google Pixel 8", "cnn-v1-e12-fp16", MetricsSummary(40.5, 71.0, 495, 6))

    private fun api(code: Int): MetricsApi {
        val client = OkHttpClient.Builder().addInterceptor { chain ->
            sent += chain.request()
            Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(code).message("m")
                .body("{}".toResponseBody("application/json".toMediaType())).build()
        }.build()
        return MetricsApi("http://server:8080", client)
    }

    @Test
    fun postsTheBatchAsJson() {
        runBlocking { api(201).send(report) }

        val request = sent.single()
        assertEquals("POST", request.method)
        assertEquals("http://server:8080/api/metrics", request.url.toString())
        val body = request.body!!
        assertEquals("application", body.contentType()!!.type)
        assertEquals("json", body.contentType()!!.subtype)

        val json = JSONObject(Buffer().also(body::writeTo).readUtf8())
        assertEquals(6, json.length()) // the server refuses unknown fields
        assertEquals("Google Pixel 8", json.getString("device"))
        assertEquals("cnn-v1-e12-fp16", json.getString("model_version"))
        assertEquals(40.5, json.getDouble("latency_p50_ms"), 0.0)
        assertEquals(71.0, json.getDouble("latency_p95_ms"), 0.0)
        assertEquals(495, json.getInt("n_predictions"))
        assertEquals(6, json.getInt("n_gestures"))
    }

    @Test
    fun aRefusedBatchThrows() {
        assertThrows(IOException::class.java) { runBlocking { api(422).send(report) } }
    }
}
