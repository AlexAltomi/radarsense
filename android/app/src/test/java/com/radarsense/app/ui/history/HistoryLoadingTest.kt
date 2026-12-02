package com.radarsense.app.ui.history

import com.radarsense.app.domain.GestureLog
import com.radarsense.app.domain.GestureRecord
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/** The History screen shows grey placeholders until the database has answered once, and not a false "nothing saved". */
@OptIn(ExperimentalCoroutinesApi::class)
class HistoryLoadingTest {
    private class SilentLog : GestureLog {
        val rows = MutableSharedFlow<List<GestureRecord>>()
        override suspend fun add(record: GestureRecord) = Unit
        override fun records(): Flow<List<GestureRecord>> = rows
        override suspend fun clear() = Unit
    }

    private class BrokenLog : GestureLog {
        override suspend fun add(record: GestureRecord) = Unit
        override fun records(): Flow<List<GestureRecord>> = flow { throw IllegalStateException("locked") }
        override suspend fun clear() = Unit
    }

    @Before
    fun setUp() = Dispatchers.setMain(UnconfinedTestDispatcher())

    @After
    fun tearDown() = Dispatchers.resetMain()

    @Test
    fun theStateIsLoadingUntilTheFirstReadArrives() = runTest {
        val log = SilentLog()
        val vm = HistoryViewModel(log)
        assertTrue(vm.state.value.loading)
        log.rows.emit(emptyList())
        assertFalse("an empty answer is still an answer", vm.state.value.loading)
    }

    @Test
    fun theMappingArrivingFirstDoesNotEndTheLoading() = runTest {
        val vm = HistoryViewModel(SilentLog()) // the default mapping flow emits at once
        assertTrue(vm.state.value.loading)
    }

    @Test
    fun aFailedReadEndsTheLoadingAndShowsTheError() {
        val vm = HistoryViewModel(BrokenLog())
        assertFalse(vm.state.value.loading)
        assertNotNull(vm.state.value.error)
        assertEquals(0, vm.state.value.total)
    }

    @Test
    fun aStateBuiltFromRecordsIsNeverLoading() {
        assertFalse(HistoryUiState.from(emptyList(), null, emptyMap()).loading)
    }
}
