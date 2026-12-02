package com.radarsense.app.ui.stream

/** How the status looks: a dot colour comes from the level, and the words always say the same thing. */
enum class StatusLevel { Idle, Busy, Good, Problem }

data class ConnectStatus(val level: StatusLevel, val title: String, val detail: String?)

/** The status in plain words for the Connect screen. Plain Kotlin, so it can be tested on the laptop. */
fun connectStatus(status: StreamStatus): ConnectStatus = when (status) {
    StreamStatus.Idle -> ConnectStatus(StatusLevel.Idle, "Not connected", "Press Start to replay a recording.")
    StreamStatus.Connecting -> ConnectStatus(StatusLevel.Busy, "Connecting", "Reaching the replay server.")
    StreamStatus.Streaming -> ConnectStatus(StatusLevel.Good, "Streaming", "Replaying from the server.")
    is StreamStatus.Reconnecting ->
        ConnectStatus(StatusLevel.Busy, "Reconnecting", "Attempt ${status.attempt}: ${status.reason}")
    is StreamStatus.Failed -> ConnectStatus(StatusLevel.Problem, "Couldn't stream", status.message)
}
