package com.radarsense.app.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.size
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.test.captureToImage
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.unit.dp
import androidx.compose.ui.graphics.asAndroidBitmap
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test

class FadingEdgesTest {
    @get:Rule
    val rule = createComposeRule()

    @Test
    fun theTopAndBottomRowsFadeIntoTheBackgroundAndTheMiddleStaysSolid() {
        rule.setContent {
            Box(Modifier.size(100.dp).background(Color.Black).testTag("frame")) {
                Box(Modifier.fillMaxSize().fadingEdges(top = 24.dp, bottom = 24.dp).background(Color.Red))
            }
        }
        val bitmap = rule.onNodeWithTag("frame").captureToImage().asAndroidBitmap()
        val x = bitmap.width / 2
        fun red(y: Int) = (bitmap.getPixel(x, y) shr 16) and 0xFF
        val middle = red(bitmap.height / 2)
        assertTrue("middle must stay solid red, was $middle", middle > 240)
        assertTrue("top row must be faded, was ${red(1)}", red(1) < middle / 4)
        assertTrue("bottom row must be faded, was ${red(bitmap.height - 2)}", red(bitmap.height - 2) < middle / 4)
    }
}
