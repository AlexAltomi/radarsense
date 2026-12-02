package com.radarsense.app.ui.settings

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import com.radarsense.app.domain.ModelCardInfo
import com.radarsense.app.domain.ModelCardResult
import com.radarsense.app.ui.theme.RadarSenseTheme
import org.junit.Rule
import org.junit.Test

class SettingsScreenSectionsTest {
    @get:Rule
    val rule = createComposeRule()

    private fun show() {
        val card = ModelCardResult.Ok(ModelCardInfo("cnn-v1", "cnn-v1-e12-fp16", listOf("none", "label1"), 0.929))
        rule.setContent {
            RadarSenseTheme {
                SettingsScreen(
                    state = SettingsUiState(modelCard = card),
                    onServerUrlChange = {},
                    onThresholdChange = {},
                    onCooldownChange = {},
                    onActionChange = { _, _ -> },
                    onSave = {},
                    onReset = {},
                    onCheckForUpdate = {},
                )
            }
        }
    }

    @Test
    fun theModelDetailsAreHiddenUntilTheModelSectionIsOpened() {
        show()
        rule.onNodeWithText("Validation macro-F1: 0.929").assertDoesNotExist()
        rule.onNodeWithText("Model").performScrollTo().performClick()
        rule.onNodeWithText("Validation macro-F1: 0.929").performScrollTo().assertIsDisplayed()
    }

    @Test
    fun theModelVersionShowsWhileTheSectionIsClosed() {
        show()
        rule.onNodeWithText("cnn-v1-e12-fp16").performScrollTo().assertIsDisplayed()
    }

    @Test
    fun theDatasetCreditIsOneTapAwayAndTheLicenceShowsBeforeThat() {
        show()
        rule.onNodeWithText("Dataset credit · CC BY 4.0").performScrollTo().assertIsDisplayed()
        rule.onNodeWithText(DATASET_CREDIT).assertDoesNotExist()
        rule.onNodeWithText("About").performScrollTo().performClick()
        rule.onNodeWithText(DATASET_CREDIT).performScrollTo().assertIsDisplayed()
    }
}
