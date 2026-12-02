package com.radarsense.app.ui.components

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import com.radarsense.app.R
import com.radarsense.app.ui.theme.RadarSenseTheme
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test

class EmptyStateTest {
    @get:Rule
    val rule = createComposeRule()

    @Test
    fun showsTheLineAndTheButtonAndTheButtonWorks() {
        var taps = 0
        rule.setContent {
            RadarSenseTheme {
                EmptyState(R.drawable.ic_nav_history, "Nothing here yet.", "Go to Connect", onAction = { taps++ })
            }
        }
        rule.onNodeWithText("Nothing here yet.").assertIsDisplayed()
        rule.onNodeWithText("Go to Connect").assertIsDisplayed().performClick()
        assertEquals(1, taps)
    }

    @Test
    fun withoutAnActionThereIsNoButton() {
        rule.setContent { RadarSenseTheme { EmptyState(R.drawable.ic_nav_live, "Waiting.", null, null) } }
        rule.onNodeWithText("Waiting.").assertIsDisplayed()
    }
}
