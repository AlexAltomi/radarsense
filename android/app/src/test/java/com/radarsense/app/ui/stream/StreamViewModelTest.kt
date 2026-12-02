package com.radarsense.app.ui.stream

import androidx.lifecycle.viewModelScope
import com.radarsense.app.data.net.FrameSource
import com.radarsense.app.data.net.StartRequest
import com.radarsense.app.data.net.StreamEvent
import com.radarsense.app.domain.Action
import com.radarsense.app.domain.AppSettings
import com.radarsense.app.domain.Check
import com.radarsense.app.domain.DefaultSettingsProvider
import com.radarsense.app.domain.Frame
import com.radarsense.app.domain.SettingsProvider
import com.radarsense.app.domain.GestureClassifier
import com.radarsense.app.domain.GestureLog
import com.radarsense.app.domain.GestureRecord
import com.radarsense.app.domain.MetricsReport
import com.radarsense.app.domain.MetricsSink
import com.radarsense.app.domain.MetricsSummary
import com.radarsense.app.domain.NoMetricsSink
import com.radarsense.app.domain.NoGestureLog
import com.radarsense.app.domain.Prediction
import java.io.IOException
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/**
 * Tests the wiring in [StreamViewModel] with a fake frame source and a fake classifier. The detector itself is
 * tested in GestureDetectorTest; here the question is whether the view model feeds it correctly.
 *
 * Frames go in one at a time. After every frame that completes a window, the test waits until the window has been
 * classified (or dropped), so the results do not depend on thread timing.
 */
@OptIn(ExperimentalCoroutinesApi::class)
class StreamViewModelTest {
    private val none = 0
    private val gestureA = 2 // "label2"

    private class FakeSource : FrameSource {
        val events = Channel<StreamEvent>(Channel.UNLIMITED)
        override fun stream(url: String, start: StartRequest): Flow<StreamEvent> = events.receiveAsFlow()
    }

    /** Returns the scripted predictions in order, and the last one again after that. */
    private class FakeClassifier(private val script: List<Prediction>) : GestureClassifier {
        val calls = AtomicInteger(0)
        @Volatile var closed = false
        @Volatile var gate: CountDownLatch? = null // when set, classify() waits for it
        val entered = CountDownLatch(1)
        override val modelVersion = "test-model"
        @Volatile var atEntry: FloatArray? = null // copy of the input when classify() started
        @Volatile var atExit: FloatArray? = null // copy of the input just before classify() returned

        override fun classify(window: FloatArray): Prediction {
            val index = calls.getAndIncrement()
            if (index == 0) atEntry = window.copyOf()
            entered.countDown()
            gate?.await(10, TimeUnit.SECONDS)
            if (index == 0) atExit = window.copyOf()
            return script[minOf(index, script.lastIndex)]
        }

        override fun close() {
            closed = true
        }
    }

    private fun prediction(classIndex: Int, confidence: Float = 0.9f) =
        Prediction(classIndex, confidence, FloatArray(GestureClassifier.NUM_CLASSES))

    private val baseNanos = 1_000_000_000L
    private val clockNanos = AtomicLong(0)
    private val source = FakeSource()
    private var nextSeq = 0L
    private var framesSinceClear = 0
    private var windowsDue = 0L
    private lateinit var classifier: FakeClassifier
    private lateinit var vm: StreamViewModel
    private var settingsProvider: SettingsProvider = DefaultSettingsProvider

    private var gestureLog: GestureLog = NoGestureLog

    /** History held in memory. With [broken] set, every save fails. */
    private class FakeLog(private val broken: Boolean = false) : GestureLog {
        val saved = CopyOnWriteArrayList<GestureRecord>()
        val attempts = AtomicInteger(0)
        override suspend fun add(record: GestureRecord) {
            attempts.incrementAndGet()
            if (broken) throw IllegalStateException("disk full")
            saved.add(record)
        }
        override fun records(): Flow<List<GestureRecord>> = flowOf(saved.toList())
        override suspend fun clear() = saved.clear()
    }

    private var metrics: MetricsSink = NoMetricsSink

    /** Set by a test that cancels the view model's scope, as clearing the view model does. */
    private var viewModelCleared = false

    /** Keeps the batches. With [broken] set, every send fails. */
    private class FakeSink(private val broken: Boolean = false) : MetricsSink {
        val reports = CopyOnWriteArrayList<MetricsReport>()
        override suspend fun send(report: MetricsReport) {
            reports.add(report)
            if (broken) throw IOException("server is down")
        }
    }

    /** Settings held in memory. Tests change [settings] to show that a running stream does not notice. */
    private class FakeSettings(@Volatile var settings: AppSettings) : SettingsProvider {
        val savedUrls = CopyOnWriteArrayList<String>()
        val reads = AtomicInteger(0)
        override suspend fun current(): AppSettings {
            reads.incrementAndGet()
            return settings
        }
        override suspend fun saveServerUrl(url: String): Check<String> {
            savedUrls.add(url)
            settings = settings.copy(serverUrl = url)
            return Check.Ok(url)
        }
    }

    // Each test gets its own two threads, so tests do not share the global Default pool and nothing from one test
    // can still be running on a thread that the next test uses.
    private val ingestExecutor = Executors.newSingleThreadExecutor()
    private val inferenceExecutor = Executors.newSingleThreadExecutor()

    @Before
    fun setUp() {
        Dispatchers.setMain(UnconfinedTestDispatcher())
    }

    @After
    fun tearDown() {
        try {
            if (::classifier.isInitialized) classifier.gate?.countDown()
            if (::vm.isInitialized && !viewModelCleared) {
                vm.stop()
                // stop() works in the background. Wait until it is finished, so no coroutine of this test is still
                // running when the next test replaces Dispatchers.Main.
                waitUntil("the stream to stop") { vm.state.value.status == StreamStatus.Idle }
            }
        } finally {
            ingestExecutor.shutdown()
            inferenceExecutor.shutdown()
            Dispatchers.resetMain()
        }
    }

    private fun startWith(vararg script: Prediction) {
        classifier = FakeClassifier(script.toList())
        vm = StreamViewModel(
            classifierProvider = { classifier },
            source = source,
            clock = clockNanos::get,
            ingestDispatcher = ingestExecutor.asCoroutineDispatcher(),
            inferenceDispatcher = inferenceExecutor.asCoroutineDispatcher(),
            settingsProvider = settingsProvider,
            gestureLog = gestureLog,
            wallClock = { 1_234L },
            logDispatcher = Dispatchers.Unconfined,
            metrics = metrics,
            device = "test-device",
        )
        vm.start()
    }

    private fun waitUntil(what: String, condition: () -> Boolean) {
        val deadline = System.nanoTime() + 5_000_000_000L
        while (!condition()) {
            if (System.nanoTime() > deadline) throw AssertionError("Timed out waiting for: $what")
            Thread.sleep(2)
        }
    }

    /** Sends one frame and waits until the view model has handled it. */
    private fun send(clipStart: Boolean = false, label: Int = Frame.UNKNOWN_LABEL) {
        val seq = nextSeq++
        val frame = Frame(
            seq = seq, serverTimeMs = 0L, label = label,
            flags = if (clipStart) Frame.FLAG_CLIP_START else 0,
            // Every frame has its own pixel value, so a window decoded from other frames would look different.
            pixels = ByteArray(Frame.PAYLOAD_BYTES) { ((seq % 250) + 1).toByte() },
            receivedAtNanos = baseNanos + seq * 1_000_000L, // one millisecond between frames
        )
        if (clipStart) framesSinceClear = 0
        framesSinceClear++
        if (framesSinceClear >= 32 && (framesSinceClear - 32) % 4 == 0) windowsDue++
        source.events.trySend(StreamEvent.FrameReceived(frame))
        waitUntil("frame $seq handled") { vm.latestFrame.value === frame }
    }

    /** Sends frames until one window is due, then waits until it is classified or dropped. Returns the clock to use. */
    private fun sendWindow(clockAtDecision: Long) {
        clockNanos.set(clockAtDecision)
        val target = windowsDue + 1
        while (windowsDue < target) send()
        waitUntil("window $target classified or dropped") {
            vm.state.value.windowsClassified + vm.state.value.droppedWindows >= target
        }
    }

    private val state get() = vm.state.value

    @Test
    fun resetsTheDetectorWhenTheFrameBufferIsCleared() {
        // Without a reset, two windows of gesture A in a row would fire. A new clip between them must stop that.
        startWith(prediction(gestureA), prediction(gestureA))
        sendWindow(baseNanos) // first window: gesture A, no fire yet
        assertEquals(0, state.fireCount)

        send(clipStart = true) // the buffer is cleared; 31 more frames make the next window
        repeat(31) { send() }
        waitUntil("second window classified") { state.windowsClassified >= 2 }

        assertEquals("both windows were classified", 2, classifier.calls.get())
        assertEquals("no fire: the detector forgot the first prediction", 0, state.fireCount)
        assertEquals("-", state.fired)
    }

    @Test
    fun withoutAClearTheSamePredictionsDoFire() {
        // The control for the test above.
        startWith(prediction(gestureA), prediction(gestureA))
        sendWindow(baseNanos)
        sendWindow(baseNanos)
        assertEquals(1, state.fireCount)
    }

    @Test
    fun aWindowDueWhileTheClassifierIsBusyIsDroppedCountedAndNotQueued() {
        startWith(prediction(none))
        classifier.gate = CountDownLatch(1)

        repeat(32) { send() } // the first window goes to the classifier, which now waits at the gate
        assertTrue(classifier.entered.await(5, TimeUnit.SECONDS))
        repeat(4) { send() } // a window is due: dropped
        repeat(4) { send() } // another: dropped
        assertEquals(2L, state.droppedWindows)
        assertEquals("only the first window reached the classifier", 1, classifier.calls.get())

        classifier.gate!!.countDown() // the classifier finishes the first window
        waitUntil("first window classified") { state.windowsClassified >= 1 }
        Thread.sleep(150) // time for a queued window to show up, if there were one
        assertEquals("dropped windows were not queued", 1, classifier.calls.get())
        assertEquals(1L, state.windowsClassified)
        assertEquals(2L, state.droppedWindows)

        // The classifier is free again, so the next window is classified.
        sendWindow(baseNanos)
        assertEquals(2, classifier.calls.get())
        assertEquals(2L, state.droppedWindows)
    }

    @Test
    fun theClassifiersInputIsNotOverwrittenWhileItIsBlocked() {
        startWith(prediction(none))
        classifier.gate = CountDownLatch(1)

        repeat(32) { send() } // the first window is handed over; the classifier blocks inside classify()
        assertTrue(classifier.entered.await(5, TimeUnit.SECONDS))
        val before = classifier.atEntry!!
        assertTrue("the test needs a window with different values in it", before.distinct().size > 1)

        repeat(12) { send() } // three more windows are due while the classifier is blocked
        assertEquals(3L, state.droppedWindows)
        assertEquals("nothing was queued", 1, classifier.calls.get())

        classifier.gate!!.countDown()
        waitUntil("classifier finished the first window") { classifier.atExit != null && state.windowsClassified >= 1 }
        assertTrue(
            "the array changed while the classifier was reading it",
            before.contentEquals(classifier.atExit!!),
        )
        Thread.sleep(150)
        assertEquals("dropped windows were never classified", 1, classifier.calls.get())
        assertEquals(3L, state.droppedWindows)
    }

    @Test
    fun aPredictionFromBeforeANewSessionDoesNotCountTowardFiringInTheNextOne() {
        startWith(prediction(gestureA), prediction(gestureA))
        sendWindow(baseNanos) // session 1: one prediction of gesture A, no fire
        assertEquals(0, state.fireCount)

        vm.start() // session 2: the counters and the detector start from zero
        waitUntil("state reset") { state.windowsClassified == 0L && state.prediction == "-" }
        framesSinceClear = 0
        windowsDue = 0
        sendWindow(baseNanos) // session 2: one prediction of gesture A. Alone, it must not fire.

        assertEquals("both windows were classified", 2, classifier.calls.get())
        assertEquals("the old prediction was counted", 0, state.fireCount)
        assertEquals("-", state.fired)
    }

    @Test
    fun firesAfterTwoAgreeingPredictionsAtOrAboveTheThreshold() {
        startWith(prediction(gestureA, 0.9f), prediction(gestureA, 0.8f))
        sendWindow(baseNanos)
        assertEquals("label2", state.prediction)
        assertEquals(0, state.fireCount)

        // The second window completes with frame seq 35, which arrived at baseNanos + 35 ms. The detector fires
        // 50 ms later by the fake clock.
        sendWindow(baseNanos + 35_000_000L + 50_000_000L)
        assertEquals(1, state.fireCount)
        assertEquals("label2", state.fired)
        assertNotNull(state.latencyMs)
        assertEquals(50.0, state.latencyMs!!, 0.001)
        assertEquals(0.8f, state.confidence, 0f)
    }

    @Test
    fun doesNotFireBelowTheThreshold() {
        startWith(prediction(gestureA, 0.9f), prediction(gestureA, 0.79f))
        sendWindow(baseNanos)
        sendWindow(baseNanos)
        assertEquals(0, state.fireCount)
    }

    @Test
    fun noSecondFireInsideTheCooldown() {
        startWith(prediction(gestureA), prediction(gestureA), prediction(gestureA), prediction(gestureA))
        sendWindow(baseNanos)
        sendWindow(baseNanos) // fires
        assertEquals(1, state.fireCount)
        sendWindow(baseNanos + 100_000_000L) // 100 ms later: inside the 600 ms cooldown
        sendWindow(baseNanos + 200_000_000L)
        assertEquals(1, state.fireCount)
        assertEquals(4L, state.windowsClassified)
    }

    @Test
    fun armsAgainAfterANonePrediction() {
        startWith(
            prediction(gestureA), prediction(gestureA), // fires
            prediction(none), // after the cooldown: re-arms
            prediction(gestureA), prediction(gestureA), // fires again
        )
        sendWindow(baseNanos)
        sendWindow(baseNanos)
        assertEquals(1, state.fireCount)
        sendWindow(baseNanos + 700_000_000L) // cooldown (600 ms) is over
        sendWindow(baseNanos + 800_000_000L)
        assertEquals("one gesture is not enough right after re-arming", 1, state.fireCount)
        sendWindow(baseNanos + 900_000_000L)
        assertEquals(2, state.fireCount)
        assertEquals("label2", state.fired)
    }

    @Test
    fun aFiredGestureReachesTheDispatcherOnceEvenWhenTheSameGestureFiresTwiceInARow() {
        val nextSlide = 3 // "label3" = next slide in the default table
        startWith(
            prediction(nextSlide), prediction(nextSlide), // fires
            prediction(none), // after the cooldown: re-arms
            prediction(nextSlide), prediction(nextSlide), // fires again, the same gesture
        )
        val events = CopyOnWriteArrayList<Int>()
        val collector = CoroutineScope(Dispatchers.Unconfined).launch(start = CoroutineStart.UNDISPATCHED) {
            vm.fires.collect { events.add(it) }
        }
        try {
            assertEquals(1, vm.actions.value.slide)
            sendWindow(baseNanos)
            sendWindow(baseNanos) // first fire
            assertEquals("one fire moves the deck by one slide, not two", 2, vm.actions.value.slide)
            assertEquals(listOf(nextSlide), events.toList())

            sendWindow(baseNanos + 700_000_000L)
            sendWindow(baseNanos + 800_000_000L)
            sendWindow(baseNanos + 900_000_000L) // second fire of the same gesture
            assertEquals(2, state.fireCount)
            assertEquals("the second fire is a separate event", listOf(nextSlide, nextSlide), events.toList())
            assertEquals(3, vm.actions.value.slide)
        } finally {
            collector.cancel()
        }
    }

    /** Fires once at baseNanos, then a "none" 300 ms later, then two more of the same gesture at 400 and 500 ms. */
    private fun runCooldownScenario(): Int {
        startWith(
            prediction(gestureA), prediction(gestureA), // fires at baseNanos
            prediction(none), prediction(gestureA), prediction(gestureA),
        )
        sendWindow(baseNanos)
        sendWindow(baseNanos)
        assertEquals(1, state.fireCount)
        sendWindow(baseNanos + 300_000_000L) // "none": re-arms only if the cooldown is already over
        sendWindow(baseNanos + 400_000_000L)
        sendWindow(baseNanos + 500_000_000L)
        return state.fireCount
    }

    @Test
    fun theDefaultCooldownBlocksASecondFireAt500Ms() {
        assertEquals(1, runCooldownScenario())
    }

    @Test
    fun aShorterCooldownFromTheSettingsAllowsASecondFireEarlier() {
        settingsProvider = FakeSettings(AppSettings(cooldownMs = 200))
        assertEquals(2, runCooldownScenario())
    }

    @Test
    fun theThresholdFromTheSettingsIsUsed() {
        settingsProvider = FakeSettings(AppSettings(confidenceThreshold = 0.95f))
        startWith(prediction(gestureA, 0.9f), prediction(gestureA, 0.9f))
        sendWindow(baseNanos)
        sendWindow(baseNanos)
        assertEquals("0.9 is below the 0.95 threshold", 0, state.fireCount)
    }

    @Test
    fun aSettingChangedWhileTheStreamRunsOnlyCountsFromTheNextStream() {
        val fake = FakeSettings(AppSettings())
        settingsProvider = fake
        startWith(
            prediction(gestureA), prediction(gestureA), // fires at baseNanos
            prediction(none), prediction(gestureA), prediction(gestureA),
        )
        waitUntil("the stream has read its settings") { fake.reads.get() >= 2 } // one read at start-up, one per stream
        fake.settings = fake.settings.copy(cooldownMs = 200) // changed after the stream started
        sendWindow(baseNanos)
        sendWindow(baseNanos)
        sendWindow(baseNanos + 300_000_000L)
        sendWindow(baseNanos + 400_000_000L)
        sendWindow(baseNanos + 500_000_000L)
        assertEquals("the running stream still has the 600 ms cooldown", 1, state.fireCount)
    }

    @Test
    fun theSavedMappingIsUsedFromTheNextStreamAndTheSlideIsKept() {
        val nextSlide = 3 // "label3" = next slide in the default table
        val fake = FakeSettings(AppSettings())
        settingsProvider = fake
        startWith(prediction(nextSlide))
        sendWindow(baseNanos)
        sendWindow(baseNanos)
        assertEquals(2, vm.actions.value.slide)

        fake.settings = fake.settings.copy(actionMapping = mapOf("label3" to Action.PreviousSlide))
        vm.start()
        waitUntil("state reset") { state.windowsClassified == 0L && state.prediction == "-" }
        framesSinceClear = 0
        windowsDue = 0
        assertEquals("a new stream does not reset the slides", 2, vm.actions.value.slide)
        sendWindow(baseNanos)
        sendWindow(baseNanos)
        assertEquals(1, state.fireCount)
        assertEquals("label3 now goes back", 1, vm.actions.value.slide)
    }

    @Test
    fun theServerAddressIsSavedWhenTheStreamStartsAndShownAgainNextTime() {
        val fake = FakeSettings(AppSettings(serverUrl = "ws://192.168.1.5:8001/ws/stream"))
        settingsProvider = fake
        startWith(prediction(none))
        waitUntil("saved address shown") { state.serverUrl == "ws://192.168.1.5:8001/ws/stream" }
        vm.setServerUrl("ws://example.test:9000/ws/stream")
        vm.start()
        waitUntil("address saved") { fake.savedUrls.contains("ws://example.test:9000/ws/stream") }
    }

    @Test
    fun aBadServerAddressDoesNotStartAStreamAndIsNotSaved() {
        val fake = FakeSettings(AppSettings())
        settingsProvider = fake
        startWith(prediction(none))
        waitUntil("first start saved") { fake.savedUrls.isNotEmpty() }
        fake.savedUrls.clear()
        vm.setServerUrl("not a url")
        vm.start()
        val status = state.status
        assertTrue("expected an error but got $status", status is StreamStatus.Failed)
        assertTrue(fake.savedUrls.isEmpty())
    }

    @Test
    fun aFiredGestureIsSavedWithItsDetails() {
        val log = FakeLog()
        gestureLog = log
        startWith(prediction(gestureA, 0.9f), prediction(gestureA, 0.85f))
        sendWindow(baseNanos)
        assertTrue("nothing fired yet, so nothing is saved", log.saved.isEmpty())
        sendWindow(baseNanos + 35_000_000L + 50_000_000L)
        waitUntil("fire saved") { log.saved.size == 1 }
        val row = log.saved[0]
        assertEquals("label2", row.gesture)
        assertEquals(0.85f, row.confidence, 0f)
        assertEquals(50.0, row.latencyMs, 0.001)
        assertEquals("test-model", row.modelVersion)
        assertEquals(1_234L, row.timeMs)
        assertEquals("frames without a label", "unknown", row.expected)
    }

    @Test
    fun theScreenKnowsWhenTheLastFireHappened() {
        startWith(prediction(gestureA, 0.9f), prediction(gestureA, 0.85f))
        sendWindow(baseNanos)
        assertEquals(null, state.firedAtMs)
        sendWindow(baseNanos + 35_000_000L + 50_000_000L)
        waitUntil("fire shown") { state.fireCount == 1 }
        assertEquals(1_234L, state.firedAtMs)
    }

    @Test
    fun theExpectedGestureIsFoundInTheWindowEvenWhenTheNewestFrameHasNone() {
        val log = FakeLog()
        gestureLog = log
        startWith(prediction(gestureA), prediction(gestureA))
        repeat(10) { send(label = none) }
        repeat(8) { send(label = gestureA) }
        repeat(14) { send(label = none) } // frame 32: first window
        waitUntil("window 1") { state.windowsClassified >= 1 }
        repeat(4) { send(label = none) } // second window still holds the gesture frames
        waitUntil("fire saved") { log.saved.size == 1 }
        assertEquals("label2", log.saved[0].expected)
    }

    @Test
    fun aFireInAWindowWithoutAGestureIsSavedAsExpectedNone() {
        val log = FakeLog()
        gestureLog = log
        startWith(prediction(gestureA), prediction(gestureA))
        repeat(32) { send(label = none) }
        waitUntil("window 1") { state.windowsClassified >= 1 }
        repeat(4) { send(label = none) }
        waitUntil("fire saved") { log.saved.size == 1 }
        assertEquals("none", log.saved[0].expected)
    }

    @Test
    fun aHistoryThatCannotBeWrittenDoesNotStopTheStreamOrTheAction() {
        val log = FakeLog(broken = true)
        gestureLog = log
        val nextSlide = 3
        startWith(prediction(nextSlide), prediction(nextSlide), prediction(none))
        sendWindow(baseNanos)
        sendWindow(baseNanos)
        waitUntil("save attempted") { log.attempts.get() == 1 }
        assertEquals(2, vm.actions.value.slide)
        sendWindow(baseNanos + 700_000_000L)
        assertEquals("still classifying", 3L, state.windowsClassified)
    }

    private fun stopAndWait() {
        vm.stop()
        waitUntil("the stream to stop") { vm.state.value.status == StreamStatus.Idle }
    }

    @Test
    fun stoppingTheStreamSendsOneBatch() {
        val sink = FakeSink()
        metrics = sink
        startWith(prediction(gestureA), prediction(gestureA))
        // The two windows end with frames 31 and 35, so their results come 20 ms and 50 ms after the frame.
        sendWindow(baseNanos + 31_000_000L + 20_000_000L)
        sendWindow(baseNanos + 35_000_000L + 50_000_000L)
        assertTrue("a batch is not sent for every window", sink.reports.isEmpty())

        stopAndWait()

        assertEquals(
            listOf(MetricsReport("test-device", "test-model", MetricsSummary(20.0, 50.0, 2, 1))),
            sink.reports.toList(),
        )
    }

    @Test
    fun noWindowNoBatch() {
        val sink = FakeSink()
        metrics = sink
        startWith(prediction(none))
        repeat(10) { send() }

        stopAndWait()

        assertTrue(sink.reports.isEmpty())
    }

    @Test
    fun aBatchIsSentDuringTheStreamWhenTheIntervalHasPassed() {
        val sink = FakeSink()
        metrics = sink
        startWith(prediction(gestureA))
        sendWindow(baseNanos + 31_000_000L + 20_000_000L)
        assertTrue(sink.reports.isEmpty())

        sendWindow(baseNanos + 61_000_000_000L) // 60 s after the first window of the batch

        waitUntil("the batch of the first minute") { sink.reports.size == 1 }
        assertEquals(2, sink.reports[0].summary.predictions)
        assertEquals("a new batch starts", 1, state.windowsClassified.toInt() - 1)
        sendWindow(baseNanos + 61_100_000_000L)
        stopAndWait()
        assertEquals(listOf(2, 1), sink.reports.map { it.summary.predictions })
    }

    @Test
    fun theBatchCountsMatchTheWindowsAndFiresOnTheScreen() {
        val sink = FakeSink()
        metrics = sink
        startWith(prediction(gestureA), prediction(gestureA), prediction(none), prediction(gestureA))
        repeat(4) { sendWindow(baseNanos + 100_000_000L * it) }

        stopAndWait()

        val summary = sink.reports.single().summary
        assertEquals(state.windowsClassified.toInt(), summary.predictions)
        assertEquals(state.fireCount, summary.gestures)
    }

    @Test
    fun aWindowThrownAwayAfterAClipStartIsNotCounted() {
        val sink = FakeSink()
        metrics = sink
        startWith(prediction(gestureA))
        classifier.gate = CountDownLatch(1)
        repeat(32) { send() } // the first window waits in the classifier
        assertTrue(classifier.entered.await(5, TimeUnit.SECONDS))
        send(clipStart = true) // the buffer is emptied: the window in the classifier belongs to the old clip
        classifier.gate!!.countDown()
        waitUntil("the window left the classifier") { classifier.atExit != null }
        Thread.sleep(150) // time for the thrown-away result to be handled

        stopAndWait()

        assertEquals(0L, state.windowsClassified)
        assertTrue(sink.reports.isEmpty())
    }

    @Test
    fun aFailingSinkDoesNotStopClassification() {
        val sink = FakeSink(broken = true)
        metrics = sink
        val uncaught = CopyOnWriteArrayList<Throwable>()
        val previousHandler = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { _, error -> uncaught.add(error) }
        try {
            startWith(prediction(none))
            sendWindow(baseNanos + 31_000_000L)
            sendWindow(baseNanos + 61_000_000_000L) // the batch of the first minute is sent, and the send fails
            waitUntil("the failing send") { sink.reports.size == 1 }

            sendWindow(baseNanos + 61_100_000_000L) // the same stream goes on

            assertEquals(3L, state.windowsClassified)
            assertEquals("the error must not escape", emptyList<Throwable>(), uncaught.toList())
        } finally {
            Thread.setDefaultUncaughtExceptionHandler(previousHandler)
        }
    }

    @Test
    fun theLastBatchIsSentWhenTheViewModelIsCleared() {
        val sink = FakeSink()
        metrics = sink
        startWith(prediction(none))
        sendWindow(baseNanos)
        viewModelCleared = true

        vm.viewModelScope.cancel() // what clearing the view model does, for example when the user presses Back

        waitUntil("the batch of the cleared view model") { sink.reports.size == 1 }
        assertEquals(1, sink.reports[0].summary.predictions)
    }

    @Test
    fun theClassifierIsClosedWhenTheStreamStops() {
        startWith(prediction(none))
        sendWindow(baseNanos)
        vm.stop()
        waitUntil("classifier closed") { classifier.closed }
    }
}
