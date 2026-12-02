package com.radarsense.app.ui.history

import com.radarsense.app.domain.Action
import com.radarsense.app.domain.ActionDispatcher
import com.radarsense.app.domain.GestureLog
import com.radarsense.app.domain.GestureRecord
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Before
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class HistoryViewModelTest {
    private class FakeLog(var broken: Boolean = false) : GestureLog {
        val rows = MutableStateFlow<List<GestureRecord>>(emptyList())
        override suspend fun add(record: GestureRecord) {
            rows.value = listOf(record) + rows.value
        }
        override fun records(): Flow<List<GestureRecord>> = rows
        override suspend fun clear() {
            if (broken) throw IllegalStateException("locked")
            rows.value = emptyList()
        }
    }

    private fun record(gesture: String, id: Long) =
        GestureRecord(id, gesture, 0.9f, 40.0, "test-model", gesture, id)

    @Before
    fun setUp() {
        Dispatchers.setMain(UnconfinedTestDispatcher())
    }

    @After
    fun tearDown() {
        Dispatchers.resetMain()
    }

    @Test
    fun showsNewRecordsAsTheyArrive() {
        val log = FakeLog()
        val vm = HistoryViewModel(log)
        assertEquals(0, vm.state.value.total)
        log.rows.value = listOf(record("label2", 2), record("label3", 1))
        assertEquals(listOf(2L, 1L), vm.state.value.shown.map { it.id })
        assertEquals(2, vm.state.value.total)
    }

    @Test
    fun theFilterHidesOtherGesturesAndAlsoAppliesToNewRecords() {
        val log = FakeLog()
        val vm = HistoryViewModel(log)
        log.rows.value = listOf(record("label2", 2), record("label3", 1))
        vm.setFilter("label3")
        assertEquals(listOf(1L), vm.state.value.shown.map { it.id })
        assertEquals(2, vm.state.value.total)
        log.rows.value = listOf(record("label3", 3)) + log.rows.value
        assertEquals(listOf(3L, 1L), vm.state.value.shown.map { it.id })
        vm.setFilter(null)
        assertEquals(3, vm.state.value.shown.size)
    }

    @Test
    fun clearDeletesEverythingAlsoWhatTheFilterHides() {
        val log = FakeLog()
        val vm = HistoryViewModel(log)
        log.rows.value = listOf(record("label2", 2), record("label3", 1))
        vm.setFilter("label3")
        vm.clear()
        assertEquals(0, vm.state.value.total)
        assertEquals(0, log.rows.value.size)
    }

    @Test
    fun aFailedClearIsReportedAndTheRecordsStay() {
        val log = FakeLog(broken = true)
        val vm = HistoryViewModel(log)
        log.rows.value = listOf(record("label2", 1))
        vm.clear()
        assertNotNull(vm.state.value.error)
        assertEquals(1, vm.state.value.total)
    }

    private fun recordExpecting(gesture: String, expected: String, id: Long) =
        GestureRecord(id, gesture, 0.9f, 40.0, "test-model", expected, id)

    @Test
    fun countsListEveryGestureAndIgnoreTheFilter() {
        val log = FakeLog()
        val vm = HistoryViewModel(log)
        log.rows.value = listOf(record("label3", 3), record("label3", 2), record("label2", 1))
        vm.setFilter("label2")
        val counts = vm.state.value.counts.associate { it.gesture to it.count }
        assertEquals(mapOf("label1" to 0, "label2" to 1, "label3" to 2, "label6" to 0, "label7" to 0), counts)
    }

    @Test
    fun titlesFollowTheActionMappingAsItChanges() {
        val log = FakeLog()
        val mapping = MutableStateFlow(ActionDispatcher.DEFAULT_MAPPING)
        val vm = HistoryViewModel(log, mapping)
        log.rows.value = listOf(record("label3", 1))
        assertEquals("Next slide", vm.state.value.counts.first { it.gesture == "label3" }.title)
        mapping.value = ActionDispatcher.DEFAULT_MAPPING + ("label3" to Action.LightsOn)
        assertEquals("Lights on", vm.state.value.counts.first { it.gesture == "label3" }.title)
        assertEquals(Action.LightsOn, vm.state.value.mapping["label3"])
    }

    @Test
    fun unexpectedCountsTheRecordsThatWereNotWhatTheReplayHad() {
        val log = FakeLog()
        val vm = HistoryViewModel(log)
        log.rows.value = listOf(
            recordExpecting("label3", "label3", 3),
            recordExpecting("label3", "none", 2),
            recordExpecting("label2", "unknown", 1),
        )
        assertEquals(1, vm.state.value.unexpected)
    }
}
