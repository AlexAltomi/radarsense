package com.radarsense.app.ui.history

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
}
