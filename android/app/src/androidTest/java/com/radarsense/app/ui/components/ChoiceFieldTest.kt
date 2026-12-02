package com.radarsense.app.ui.components

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import com.radarsense.app.domain.ReplayChoices
import com.radarsense.app.ui.theme.RadarSenseTheme
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test

class ChoiceFieldTest {
    @get:Rule
    val rule = createComposeRule()

    private fun show(initial: String, enabled: Boolean = true, picked: MutableList<String> = mutableListOf()) {
        rule.setContent {
            RadarSenseTheme {
                var selected by remember { mutableStateOf(initial) }
                ChoiceField(
                    label = "Gesture",
                    selected = selected,
                    choices = ReplayChoices.gestures,
                    onSelect = {
                        selected = it
                        picked += it
                    },
                    enabled = enabled,
                )
            }
        }
    }

    @Test
    fun showsTheLabelOfTheSelectedValue() {
        show("background")
        rule.onNodeWithText("Background (no gesture)").assertIsDisplayed()
    }

    @Test
    fun opensTheListAndReportsTheValueThatWasPicked() {
        val picked = mutableListOf<String>()
        show("any", picked = picked)
        rule.onNodeWithText("Any gesture").performClick()
        rule.onNodeWithText("label2").performClick()
        assertEquals(listOf("label2"), picked)
        rule.onNodeWithText("label2").assertIsDisplayed() // the field now shows the pick and the list is closed
    }

    @Test
    fun aDisabledFieldDoesNotOpen() {
        show("any", enabled = false)
        rule.onNodeWithText("Any gesture").performClick()
        rule.onNodeWithText("label2").assertDoesNotExist()
    }

    @Test
    fun aStoredValueThatIsNotInTheListIsStillShown() {
        show("user99-from-an-older-version")
        rule.onNodeWithText("user99-from-an-older-version").assertIsDisplayed()
    }
}
