package com.radarsense.app.ui.settings

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import com.radarsense.app.domain.SettingsField
import com.radarsense.app.ui.theme.RadarSenseTheme
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test

class SettingsScreenLayoutTest {
    @get:Rule
    val rule = createComposeRule()

    private var saved = 0
    private var reset = 0

    private fun show(state: SettingsUiState = SettingsUiState()) {
        rule.setContent {
            RadarSenseTheme {
                SettingsScreen(
                    state = state,
                    onServerUrlChange = {},
                    onThresholdChange = {},
                    onCooldownChange = {},
                    onActionChange = { _, _ -> },
                    onSave = { saved++ },
                    onReset = { reset++ },
                    onCheckForUpdate = {},
                )
            }
        }
    }

    @Test
    fun theSettingsAreGroupedInCardsWithTheirOwnTitles() {
        show()
        for (title in listOf("Connection", "Detection", "Gesture actions")) {
            rule.onNodeWithText(title).performScrollTo().assertIsDisplayed()
        }
    }

    @Test
    fun everyGestureHasItsOwnPicker() {
        show()
        for (gesture in listOf("label1", "label2", "label3", "label6", "label7")) {
            rule.onNodeWithText(gesture).performScrollTo().assertIsDisplayed()
        }
    }

    @Test
    fun saveAndResetAreBothOneTapAwayAndWork() {
        show()
        rule.onNodeWithText("Save").performScrollTo().performClick()
        rule.onNodeWithText("Reset to defaults").performScrollTo().performClick()
        assertEquals(1, saved)
        assertEquals(1, reset)
    }

    @Test
    fun aFieldErrorShowsNextToItsField() {
        show(SettingsUiState(errors = mapOf(SettingsField.Threshold to "Use a number from 0.5 to 1.0")))
        rule.onNodeWithText("Use a number from 0.5 to 1.0").performScrollTo().assertIsDisplayed()
    }
}
