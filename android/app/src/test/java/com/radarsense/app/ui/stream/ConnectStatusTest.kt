package com.radarsense.app.ui.stream

import org.junit.Assert.assertEquals
import org.junit.Test

class ConnectStatusTest {
    @Test
    fun stoppedIsNotConnectedAndSaysHowToStart() {
        assertEquals(
            ConnectStatus(StatusLevel.Idle, "Not connected", "Press Start to replay a recording."),
            connectStatus(StreamStatus.Idle),
        )
    }

    @Test
    fun connectingAndReconnectingAreBusyAndSayWhy() {
        assertEquals(
            ConnectStatus(StatusLevel.Busy, "Connecting", "Reaching the replay server."),
            connectStatus(StreamStatus.Connecting),
        )
        assertEquals(
            ConnectStatus(StatusLevel.Busy, "Reconnecting", "Attempt 2: timeout"),
            connectStatus(StreamStatus.Reconnecting(2, "timeout")),
        )
    }

    @Test
    fun streamingIsGood() {
        assertEquals(
            ConnectStatus(StatusLevel.Good, "Streaming", "Replaying from the server."),
            connectStatus(StreamStatus.Streaming),
        )
    }

    @Test
    fun aFailureIsAProblemWithItsReason() {
        assertEquals(
            ConnectStatus(StatusLevel.Problem, "Couldn't stream", "boom"),
            connectStatus(StreamStatus.Failed("boom")),
        )
    }
}
