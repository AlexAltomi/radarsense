package com.radarsense.app.domain

/** The plain-language name of what an action does. A gesture with no action is "Nothing". */
fun actionTitle(action: Action?): String = when (action) {
    Action.PreviousSlide -> "Previous slide"
    Action.NextSlide -> "Next slide"
    Action.PlayPause -> "Play / pause"
    Action.LightsOff -> "Lights off"
    Action.LightsOn -> "Lights on"
    null -> "Nothing"
}
