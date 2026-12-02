package com.radarsense.app.ui.actions

import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithText
import com.radarsense.app.domain.ActionState
import com.radarsense.app.domain.ActionDispatcher
import com.radarsense.app.ui.theme.RadarSenseTheme
import org.junit.Rule
import org.junit.Test

class ActionsScreenTest {
    @get:Rule
    val rule = createComposeRule()

    private fun show(state: ActionState, mapping: Map<String, com.radarsense.app.domain.Action> = ActionDispatcher.DEFAULT_MAPPING) {
        rule.setContent { RadarSenseTheme { ActionsScreen(state, mapping = mapping) } }
    }

    @Test
    fun theSlideCardShowsWhereYouAreAndWhichGesturesMove() {
        show(ActionState(slide = 3))
        rule.onNodeWithText("Slide 3 of 5").assertIsDisplayed()
        rule.onNodeWithText("Previous slide").assertIsDisplayed()
        rule.onNodeWithText("Triggered by label2").assertIsDisplayed()
        rule.onNodeWithText("Next slide").assertIsDisplayed()
        rule.onNodeWithText("Triggered by label3").assertIsDisplayed()
    }

    @Test
    fun playbackShowsItsStateAndTheGestureThatToggles() {
        show(ActionState(playing = true))
        rule.onNodeWithText("Playing").assertIsDisplayed()
        rule.onNodeWithText("Play / pause").assertIsDisplayed()
        rule.onNodeWithText("Triggered by label1").assertIsDisplayed()
    }

    @Test
    fun playbackSaysPausedWhenItIs() {
        show(ActionState(playing = false))
        rule.onNodeWithText("Paused").assertIsDisplayed()
    }

    @Test
    fun theLightsSayOnOrOffAndNameBothGestures() {
        show(ActionState(lights = listOf(true, true)))
        rule.onNodeWithText("Lights on").assertIsDisplayed()
        rule.onNodeWithText("Turn lights off").assertIsDisplayed()
        rule.onNodeWithText("Triggered by label6").assertIsDisplayed()
        rule.onNodeWithText("Turn lights on").assertIsDisplayed()
        rule.onNodeWithText("Triggered by label7").assertIsDisplayed()
    }

    @Test
    fun darkLightsSayOff() {
        show(ActionState(lights = listOf(false, false)))
        rule.onNodeWithText("Lights off").assertIsDisplayed()
    }

    @Test
    fun withNoMappingEveryActionSaysNoGestureIsAssigned() {
        show(ActionState(), mapping = emptyMap())
        rule.onAllNodesWithText("No gesture assigned").assertCountEquals(5)
    }
}
