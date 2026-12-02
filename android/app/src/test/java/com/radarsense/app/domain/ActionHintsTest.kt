package com.radarsense.app.domain

import org.junit.Assert.assertEquals
import org.junit.Test

class ActionHintsTest {
    private val mapping = ActionDispatcher.DEFAULT_MAPPING

    @Test
    fun anActionNamesTheGestureThatTriggersIt() {
        assertEquals("Triggered by label3", ActionHints.trigger(Action.NextSlide, mapping))
        assertEquals("Triggered by label6", ActionHints.trigger(Action.LightsOff, mapping))
    }

    @Test
    fun anActionWithNoGestureSaysSo() {
        assertEquals("No gesture assigned", ActionHints.trigger(Action.NextSlide, emptyMap()))
    }

    @Test
    fun severalGesturesForOneActionAreAllNamed() {
        val both = mapping + ("label7" to Action.NextSlide)
        assertEquals("Triggered by label3 or label7", ActionHints.trigger(Action.NextSlide, both))
    }

    @Test
    fun theHintFollowsTheMappingThatIsInUse() {
        val swapped = mapping + ("label3" to Action.PreviousSlide) + ("label2" to Action.NextSlide)
        assertEquals("Triggered by label2", ActionHints.trigger(Action.NextSlide, swapped))
        assertEquals("Triggered by label3", ActionHints.trigger(Action.PreviousSlide, swapped))
    }
}
