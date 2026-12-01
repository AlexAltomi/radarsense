package com.radarsense.app.data.net

import com.radarsense.app.domain.MetricsReport
import com.radarsense.app.domain.MetricsSink
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject

/** Sends metrics batches to the RadarSense API. No token is needed. */
class MetricsApi(
    baseUrl: String = ModelApi.DEFAULT_URL,
    private val client: OkHttpClient = OkHttpClient.Builder().callTimeout(10, TimeUnit.SECONDS).build(),
) : MetricsSink {
    private val metrics = baseUrl.toHttpUrl().newBuilder().addPathSegments("api/metrics").build()

    override suspend fun send(report: MetricsReport) = withContext(Dispatchers.IO) {
        val json = JSONObject()
            .put("device", report.device)
            .put("model_version", report.modelVersion)
            .put("latency_p50_ms", report.summary.latencyP50Ms)
            .put("latency_p95_ms", report.summary.latencyP95Ms)
            .put("n_predictions", report.summary.predictions)
            .put("n_gestures", report.summary.gestures)
        val body = json.toString().toRequestBody("application/json".toMediaType())
        client.newCall(Request.Builder().url(metrics).post(body).build()).execute().use { response ->
            if (!response.isSuccessful) throw IOException("The server answered ${response.code}.")
        }
    }
}
