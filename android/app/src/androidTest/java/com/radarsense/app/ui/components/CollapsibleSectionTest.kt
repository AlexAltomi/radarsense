package com.radarsense.app.ui.components

import androidx.compose.material3.Text
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.assert
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import com.radarsense.app.ui.theme.RadarSenseTheme
import org.junit.Rule
import org.junit.Test

class CollapsibleSectionTest {
    @get:Rule
    val rule = createComposeRule()

    private fun show() {
        rule.setContent {
            RadarSenseTheme {
                CollapsibleSection(title = "Model", summary = "cnn-v1-e12-fp16") {
                    Text("Validation macro-F1: 0.929")
                }
            }
        }
    }

    private fun state(value: String) = SemanticsMatcher.expectValue(SemanticsProperties.StateDescription, value)

    @Test
    fun startsClosedWithOnlyTheTitleAndTheSummary() {
        show()
        rule.onNodeWithText("Model").assertIsDisplayed()
        rule.onNodeWithText("cnn-v1-e12-fp16").assertIsDisplayed()
        rule.onNodeWithText("Validation macro-F1: 0.929").assertDoesNotExist()
    }

    @Test
    fun opensWhenTheTitleIsTapped() {
        show()
        rule.onNodeWithText("Model").performClick()
        rule.onNodeWithText("Validation macro-F1: 0.929").assertIsDisplayed()
    }

    @Test
    fun closesAgainOnASecondTap() {
        show()
        rule.onNodeWithText("Model").performClick()
        rule.onNodeWithText("Model").performClick()
        rule.onNodeWithText("Validation macro-F1: 0.929").assertDoesNotExist()
    }

    @Test
    fun tellsAccessibilityServicesWhetherItIsOpen() {
        show()
        rule.onNodeWithText("Model").assert(state("Collapsed"))
        rule.onNodeWithText("Model").performClick()
        rule.onNodeWithText("Model").assert(state("Expanded"))
    }
}
