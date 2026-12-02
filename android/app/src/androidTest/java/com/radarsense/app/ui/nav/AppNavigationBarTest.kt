package com.radarsense.app.ui.nav

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.width
import androidx.compose.ui.Modifier
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsNotSelected
import androidx.compose.ui.test.assertIsSelected
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.unit.dp
import com.radarsense.app.ui.theme.RadarSenseTheme
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test

class AppNavigationBarTest {
    @get:Rule
    val rule = createComposeRule()

    @Test
    fun allFiveScreensAreVisibleOnANarrowPhone() {
        // The old row of buttons pushed Settings off a 360 dp screen.
        rule.setContent {
            RadarSenseTheme {
                Box(Modifier.width(360.dp)) { AppNavigationBar(selected = Screen.Connect, onSelect = {}) }
            }
        }
        for (screen in Screen.entries) rule.onNodeWithText(screen.title).assertIsDisplayed()
    }

    @Test
    fun onlyTheCurrentScreenIsMarkedSelected() {
        rule.setContent { RadarSenseTheme { AppNavigationBar(selected = Screen.History, onSelect = {}) } }
        rule.onNodeWithText("History").assertIsSelected()
        for (screen in Screen.entries.filter { it != Screen.History }) rule.onNodeWithText(screen.title).assertIsNotSelected()
    }

    @Test
    fun tappingAnItemReportsThatScreen() {
        val picked = mutableListOf<Screen>()
        rule.setContent { RadarSenseTheme { AppNavigationBar(selected = Screen.Connect, onSelect = { picked += it }) } }
        rule.onNodeWithText("Settings").performClick()
        assertEquals(listOf(Screen.Settings), picked)
    }
}
