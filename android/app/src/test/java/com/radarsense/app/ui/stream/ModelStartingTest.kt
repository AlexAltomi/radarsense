package com.radarsense.app.ui.stream

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelStartingTest {
    @Test
    fun streamingWithNoFinishedWindowYetMeansTheModelIsStarting() {
        assertTrue(StreamUiState(status = StreamStatus.Streaming, windowsClassified = 0).modelStarting)
    }

    @Test
    fun onceAWindowIsClassifiedTheModelHasStarted() {
        assertFalse(StreamUiState(status = StreamStatus.Streaming, windowsClassified = 1).modelStarting)
    }

    @Test
    fun otherStatusesAreNeverModelStarting() {
        assertFalse(StreamUiState(status = StreamStatus.Idle).modelStarting)
        assertFalse(StreamUiState(status = StreamStatus.Failed("no")).modelStarting)
        assertFalse(StreamUiState(status = StreamStatus.Connecting).modelStarting)
        assertFalse(StreamUiState(status = StreamStatus.Reconnecting(attempt = 1, reason = "lost")).modelStarting)
    }
}
