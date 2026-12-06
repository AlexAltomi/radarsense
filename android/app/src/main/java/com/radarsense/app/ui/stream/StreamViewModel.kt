package com.radarsense.app.ui.stream

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.radarsense.app.data.net.FrameSource
import com.radarsense.app.data.net.FrameStreamClient
import com.radarsense.app.data.net.ServerMessage
import com.radarsense.app.data.net.StartRequest
import com.radarsense.app.data.net.StreamEvent
import com.radarsense.app.data.net.StreamProtocol
import com.radarsense.app.domain.ActionDispatcher
import com.radarsense.app.domain.ActionState
import com.radarsense.app.domain.AppSettings
import com.radarsense.app.domain.Check
import com.radarsense.app.domain.DefaultSettingsProvider
import com.radarsense.app.domain.SettingsProvider
import com.radarsense.app.domain.SettingsValidation
import com.radarsense.app.domain.Frame
import com.radarsense.app.domain.FrameBuffer
import com.radarsense.app.domain.GestureClassifier
import com.radarsense.app.domain.GestureDetector
import com.radarsense.app.domain.GestureLog
import com.radarsense.app.domain.GestureRecord
import com.radarsense.app.domain.MetricsCollector
import com.radarsense.app.domain.MetricsReport
import com.radarsense.app.domain.MetricsSink
import com.radarsense.app.domain.MetricsSummary
import com.radarsense.app.domain.NoMetricsSink
import com.radarsense.app.domain.NoGestureLog
import com.radarsense.app.domain.ModelClasses
import com.radarsense.app.domain.WindowDecoder
import java.io.IOException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.retryWhen
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

sealed interface StreamStatus {
    data object Idle : StreamStatus
    data object Connecting : StreamStatus
    data object Streaming : StreamStatus
    data class Reconnecting(val attempt: Long, val reason: String) : StreamStatus
    data class Failed(val message: String) : StreamStatus
}

data class StreamUiState(
    val serverUrl: String = StreamProtocol.DEFAULT_URL,
    val user: String = "any",
    val gesture: String = "any",
    val status: StreamStatus = StreamStatus.Idle,
    val classes: List<String> = emptyList(),
    /** Expected gesture of the newest frame, from the header's true label. */
    val expected: String = "-",
    val fps: Double = 0.0,
    val framesReceived: Long = 0,
    val lostFrameResets: Int = 0,
    /** Class name of the newest prediction (neutral model-card names), or "-" before the first one. */
    val prediction: String = "-",
    /** Softmax probability of the newest prediction, 0..1. */
    val confidence: Float = 0f,
    /** Class name of the gesture that fired last, or "-". */
    val fired: String = "-",
    /** How many times a gesture has fired since the stream started. Lets the UI see a repeat of the same gesture. */
    val fireCount: Int = 0,
    /** Time from the arrival of the window-completing frame to the detector firing, for the last fire. Null if none. */
    val latencyMs: Double? = null,
    /** Wall-clock time of the last fire in milliseconds, or null. The Live screen turns it into "12 s ago". */
    val firedAtMs: Long? = null,
    /** Windows that were due while the classifier was still busy and were skipped. */
    val droppedWindows: Long = 0,
    /** Windows that the classifier has finished. */
    val windowsClassified: Long = 0,
) {
    /** Streaming, but the first window has not been classified yet: the model is still warming up. */
    val modelStarting: Boolean get() = status is StreamStatus.Streaming && windowsClassified == 0L
}

/**
 * Shared by the Connect and Live screens. Owns the stream, the frame buffer and the classification of windows.
 *
 * Two coroutines work side by side:
 * - Ingestion (the stream collector) reads frames, fills the frame buffer, and every 4th frame after the buffer is
 *   full it decodes the newest window and hands it over. It never waits for the classifier.
 * - Inference takes the handed-over window, runs the classifier, and gives the probabilities to the detector.
 *   It owns the detector. It never runs on the main thread.
 *
 * Only one window can be in the classifier at a time. If a window is due while the classifier is still busy, that
 * window is dropped and counted. Windows are never queued, so latency cannot grow without bound.
 *
 * The UI reads [state], which changes a few times per second, and [latestFrame], which changes on every frame.
 */
class StreamViewModel(
    /** Makes the classifier. Called on the inference thread when a stream starts, and the result is closed when it ends. */
    private val classifierProvider: () -> GestureClassifier,
    private val source: FrameSource = FrameStreamClient(),
    /** Nanosecond clock for the detector's cooldown and for latency. Tests pass a fake one. */
    private val clock: () -> Long = System::nanoTime,
    private val ingestDispatcher: CoroutineDispatcher = Dispatchers.Default,
    private val inferenceDispatcher: CoroutineDispatcher = Dispatchers.Default,
    /** Turns fired gestures into slide, play and light changes. Touched only on the main thread. */
    private val actionDispatcher: ActionDispatcher = ActionDispatcher(),
    /** Gives the detector settings, the action mapping and the saved address. Read when a stream starts, not later. */
    private val settingsProvider: SettingsProvider = DefaultSettingsProvider,
    /** Where fired gestures are saved. */
    private val gestureLog: GestureLog = NoGestureLog,
    /** Wall-clock time in milliseconds for the history. */
    private val wallClock: () -> Long = System::currentTimeMillis,
    private val logDispatcher: CoroutineDispatcher = Dispatchers.IO,
    /** Where batches of latency and gesture counts go. Sent on [logDispatcher]. */
    private val metrics: MetricsSink = NoMetricsSink,
    /** Name of this device in the metrics. */
    private val device: String = "unknown",
) : ViewModel() {
    private val _state = MutableStateFlow(StreamUiState())
    val state: StateFlow<StreamUiState> = _state.asStateFlow()

    // Every fired gesture is sent here as its own event (the class index), so two fires of the same gesture in a
    // row are two events. The buffer is large so that a slow collector does not lose events.
    private val _fires = MutableSharedFlow<Int>(extraBufferCapacity = 64)
    val fires: SharedFlow<Int> = _fires.asSharedFlow()

    private val _actions = MutableStateFlow(actionDispatcher.state)
    /** The state of the Actions screen. It lives here, so it survives switching screens and the stream keeps running. */
    val actions: StateFlow<ActionState> = _actions.asStateFlow()

    init {
        // UNDISPATCHED: the collector is subscribed before the constructor returns, so no fire can be missed.
        viewModelScope.launch(start = CoroutineStart.UNDISPATCHED) {
            fires.collect { classIndex ->
                actionDispatcher.dispatch(classIndex)
                _actions.value = actionDispatcher.state
            }
        }
    }

    // True once the user has typed in the server field, so the saved address does not overwrite their text.
    private var serverUrlEdited = false

    init {
        // Show the saved server address on the Connect screen.
        viewModelScope.launch {
            val saved = try {
                settingsProvider.current().serverUrl
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                return@launch // keep the default address
            }
            if (!serverUrlEdited) _state.update { it.copy(serverUrl = saved) }
        }
    }

    private val _latestFrame = MutableStateFlow<Frame?>(null)
    val latestFrame: StateFlow<Frame?> = _latestFrame.asStateFlow()

    /** The newest 32 frames. Touched only from the ingestion coroutine. */
    private val buffer = FrameBuffer()
    private var job: Job? = null

    // Frame rate, measured over about one second.
    private var rateWindowStart = 0L
    private var rateWindowFrames = 0
    private var framesReceived = 0L

    // Hand-over between ingestion and inference.
    private val decoder = WindowDecoder() // ingestion writes decoder.output, but only while inference is idle
    private val busy = AtomicBoolean(false) // true from hand-over until the classifier is done with the window
    private val work = Channel<Unit>(1) // "a window is ready"; never holds more than one, because of [busy]
    private val clearEpoch = AtomicInteger(0) // goes up every time the frame buffer is emptied
    @Volatile private var windowEpoch = 0 // clearEpoch when the window was decoded
    @Volatile private var windowReceivedAtNanos = 0L // arrival time of the frame that completed the window
    @Volatile private var windowLabel = Frame.UNKNOWN_LABEL // true label found in the window, see labelInWindow()
    private var droppedWindows = 0L // ingestion only

    fun setServerUrl(value: String) {
        serverUrlEdited = true
        _state.update { it.copy(serverUrl = value) }
    }
    fun setUser(value: String) = _state.update { it.copy(user = value) }
    fun setGesture(value: String) = _state.update { it.copy(gesture = value) }

    fun start() {
        val settings = _state.value
        val request = StartRequest(
            user = settings.user.trim().ifEmpty { "any" },
            gesture = settings.gesture.trim().ifEmpty { "any" },
            loop = true,
        )
        val url = settings.serverUrl.trim()
        val urlCheck = SettingsValidation.serverUrl(url)
        if (urlCheck is Check.Bad) {
            _state.update { it.copy(status = StreamStatus.Failed(urlCheck.message), fps = 0.0) }
            return
        }
        val previous = job
        job = viewModelScope.launch(ingestDispatcher) {
            previous?.cancelAndJoin()
            resetCounters()
            _state.update { it.copy(status = StreamStatus.Connecting, expected = "-", fps = 0.0) }
            val detectorSettings = loadSettingsAndSaveUrl(url)
            // The dispatcher belongs to the main thread. This is done before inference starts, so before any fire.
            withContext(Dispatchers.Main.immediate) { actionDispatcher.mapping = detectorSettings.actionMapping }
            try {
                coroutineScope {
                    val inference = launch(inferenceDispatcher) { runInference(detectorSettings) }
                    source.stream(url, request)
                        .retryWhen { cause, attempt ->
                            if (cause !is IOException) return@retryWhen false
                            val reason = cause.message ?: cause::class.java.simpleName
                            _state.update { it.copy(status = StreamStatus.Reconnecting(attempt + 1, reason), fps = 0.0) }
                            delay(StreamProtocol.reconnectDelayMs(attempt))
                            true
                        }
                        .catch { e ->
                            val message = e.message ?: e::class.java.simpleName
                            _state.update { it.copy(status = StreamStatus.Failed(message), fps = 0.0) }
                        }
                        .collect { onEvent(it) }
                    inference.cancel()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                // For example the model file could not be loaded. Without a classifier the stream is no use.
                val message = e.message ?: e::class.java.simpleName
                _state.update { it.copy(status = StreamStatus.Failed("Classifier: $message"), fps = 0.0) }
            }
        }
    }

    /**
     * Saves the address the user connected with, and reads the settings for this stream. The settings are
     * read once here, so a change made on the Settings screen waits for the next stream. If the store cannot be
     * read, the defaults are used and the stream still starts.
     */
    private suspend fun loadSettingsAndSaveUrl(url: String): AppSettings {
        try {
            settingsProvider.saveServerUrl(url)
            return settingsProvider.current()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            return AppSettings()
        }
    }

    fun stop() {
        val running = job ?: return
        job = null
        viewModelScope.launch {
            running.cancelAndJoin() // cancelling the collection sends "stop" and closes the socket
            _state.update { it.copy(status = StreamStatus.Idle, fps = 0.0, expected = "-") }
        }
    }

    private fun resetCounters() {
        buffer.clear()
        clearEpoch.incrementAndGet()
        while (work.tryReceive().isSuccess) Unit // forget a window handed over by an earlier stream
        busy.set(false)
        droppedWindows = 0
        framesReceived = 0
        rateWindowStart = 0L
        rateWindowFrames = 0
        _state.update {
            it.copy(
                framesReceived = 0, lostFrameResets = 0,
                prediction = "-", confidence = 0f, fired = "-", fireCount = 0, latencyMs = null, firedAtMs = null,
                droppedWindows = 0, windowsClassified = 0,
            )
        }
    }

    private fun onEvent(event: StreamEvent) {
        when (event) {
            is StreamEvent.Connected -> Unit // the session message follows
            is StreamEvent.FrameReceived -> onFrame(event.frame)
            is StreamEvent.Message -> when (val m = event.message) {
                is ServerMessage.Session ->
                    _state.update { it.copy(status = StreamStatus.Streaming, classes = m.classes) }
                is ServerMessage.Error ->
                    _state.update { it.copy(status = StreamStatus.Failed("Server: ${m.message}")) }
                ServerMessage.Ended, ServerMessage.Stopped ->
                    _state.update { it.copy(status = StreamStatus.Idle, fps = 0.0) }
                is ServerMessage.Unknown -> Unit
            }
        }
    }

    /** Ingestion. Runs for every frame, so apart from the occasional state update it allocates nothing. */
    private fun onFrame(frame: Frame) {
        // A cleared buffer means the next window holds frames from a new clip. Inference resets the detector when
        // it sees the new epoch; it owns the detector, so it is not touched from here.
        if (buffer.add(frame)) clearEpoch.incrementAndGet()
        framesReceived++
        if (buffer.isWindowDue()) handOverWindow(frame)
        _latestFrame.value = frame // last, so a reader that sees this frame knows it was fully handled

        val expected = labelName(frame.label)
        if (expected != _state.value.expected) _state.update { it.copy(expected = expected) }

        if (rateWindowStart == 0L) rateWindowStart = frame.receivedAtNanos
        rateWindowFrames++
        val elapsed = frame.receivedAtNanos - rateWindowStart
        if (elapsed >= 1_000_000_000L) {
            val fps = rateWindowFrames * 1e9 / elapsed
            _state.update {
                it.copy(fps = fps, framesReceived = framesReceived, lostFrameResets = buffer.lostFrameResets)
            }
            rateWindowStart = frame.receivedAtNanos
            rateWindowFrames = 0
        }
    }

    /** A window is due. Gives it to inference, or drops it if the classifier is still busy with the last one. */
    private fun handOverWindow(completingFrame: Frame) {
        if (!busy.compareAndSet(false, true)) {
            droppedWindows++
            val dropped = droppedWindows
            _state.update { it.copy(droppedWindows = dropped) }
            return
        }
        decoder.decode(buffer) // safe: inference is idle, so nobody reads decoder.output now
        windowEpoch = clearEpoch.get()
        windowReceivedAtNanos = completingFrame.receivedAtNanos
        windowLabel = labelInWindow()
        if (!work.trySend(Unit).isSuccess) busy.set(false) // cannot happen: at most one window is in flight
    }

    /**
     * The true label of the window in the buffer: the first gesture found in any of its frames. A fire often comes
     * after the gesture has ended, so the newest frame alone is not enough. Without a gesture the result is "none"
     * (class 0), or unknown if any frame had no label. Ingestion only.
     */
    private fun labelInWindow(): Int {
        var unknown = false
        for (i in 0 until buffer.size) {
            val label = buffer[i].label
            if (label == Frame.UNKNOWN_LABEL) unknown = true else if (label != GestureDetector.NONE) return label
        }
        return if (unknown) Frame.UNKNOWN_LABEL else GestureDetector.NONE
    }

    /** Saves a fired gesture without holding up inference. A history that cannot be written never stops the app. */
    private fun saveToHistory(gesture: Int, confidence: Float, latencyMs: Double, label: Int, modelVersion: String) {
        val timeMs = wallClock()
        val expected = if (label == Frame.UNKNOWN_LABEL) "unknown" else ModelClasses.name(label)
        viewModelScope.launch(logDispatcher) {
            try {
                gestureLog.add(
                    GestureRecord(timeMs, ModelClasses.name(gesture), confidence, latencyMs, modelVersion, expected),
                )
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                // The row is lost. The gesture has already done its action.
            }
        }
    }

    // Not viewModelScope: when the view model is cleared that scope is already cancelled, and the last batch,
    // which is sent as the stream ends, would never be sent. A send is bounded by the sender's own timeout.
    private val metricsScope = CoroutineScope(SupervisorJob() + logDispatcher)

    /** Sends a batch without holding up inference. A batch that cannot be sent is lost. */
    private fun sendMetrics(summary: MetricsSummary, modelVersion: String) {
        metricsScope.launch {
            try {
                metrics.send(MetricsReport(device, modelVersion, summary))
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                // For example the API is not running. The stream does not depend on it.
            }
        }
    }

    /** Inference. Takes windows one at a time, runs the classifier and feeds the detector. */
    private suspend fun runInference(settings: AppSettings) {
        // Threshold and cooldown come from the settings; the "2 in a row" rule is fixed in the detector.
        val detector = settings.newDetector()
        var appliedEpoch = clearEpoch.get()
        classifierProvider().use { classifier ->
            val collector = MetricsCollector()
            try {
                for (windowReady in work) {
                    val epoch = windowEpoch
                    val receivedAt = windowReceivedAtNanos
                    val label = windowLabel
                    val prediction = try {
                        classifier.classify(decoder.output) // probabilities, after softmax
                    } finally {
                        busy.set(false) // the window is not read any more; the next one may be handed over
                    }
                    val now = clock()

                    // The buffer was emptied since the last window: the detector forgets its old predictions.
                    val currentEpoch = clearEpoch.get()
                    if (currentEpoch != appliedEpoch) {
                        detector.reset()
                        appliedEpoch = currentEpoch
                    }
                    // The buffer was emptied while this window was in the classifier. Its frames belong to the old
                    // clip, so its result is thrown away and does not reach the detector.
                    if (epoch != currentEpoch) continue

                    val firedClass = detector.onPrediction(prediction.classIndex, prediction.confidence, now)
                    val latencyMs = if (firedClass != null) (clock() - receivedAt) / 1e6 else null
                    // Every classified window counts. The Live screen's latency is only that of the last fire.
                    collector.add((now - receivedAt) / 1e6, firedClass != null, now)
                        ?.let { sendMetrics(it, classifier.modelVersion) }
                    // Sent before the state is updated, so a reader that sees the new fire count can rely on the event
                    // having been delivered. tryEmit cannot fail with a 64-event buffer unless the collector is stuck.
                    if (firedClass != null) {
                        _fires.tryEmit(firedClass)
                        saveToHistory(firedClass, prediction.confidence, latencyMs!!, label, classifier.modelVersion)
                    }
                    _state.update {
                        it.copy(
                            prediction = ModelClasses.name(prediction.classIndex),
                            confidence = prediction.confidence,
                            windowsClassified = it.windowsClassified + 1,
                            fired = if (firedClass != null) ModelClasses.name(firedClass) else it.fired,
                            fireCount = if (firedClass != null) it.fireCount + 1 else it.fireCount,
                            latencyMs = latencyMs ?: it.latencyMs,
                            firedAtMs = if (firedClass != null) wallClock() else it.firedAtMs,
                        )
                    }
                }
            } finally {
                // The stream has ended, usually by cancellation: send what is left.
                collector.flush()?.let { sendMetrics(it, classifier.modelVersion) }
            }
        }
    }

    private fun labelName(label: Int): String =
        if (label == Frame.UNKNOWN_LABEL) "unknown" else _state.value.classes.getOrNull(label) ?: "class $label"
}
