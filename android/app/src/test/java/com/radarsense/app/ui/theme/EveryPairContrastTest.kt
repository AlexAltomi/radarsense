package com.radarsense.app.ui.theme

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.luminance
import com.radarsense.app.ui.actions.LightsPalette
import kotlin.math.max
import kotlin.math.min
import org.junit.Assert.assertTrue
import org.junit.Test

/** AA (4.5:1) for every pair of text and background that the screens really draw, beyond the basic palette test. */
class EveryPairContrastTest {
    private fun contrast(a: Color, b: Color): Double {
        val la = a.luminance().toDouble()
        val lb = b.luminance().toDouble()
        return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)
    }

    private fun assertReadable(label: String, text: Color, background: Color) {
        val ratio = contrast(text, background)
        assertTrue("$label: %.2f is below 4.5".format(ratio), ratio >= 4.5)
    }

    @Test
    fun statusColoursReadOnEveryBackgroundTheyAreDrawnOn() {
        val cases = listOf(
            Triple("light", LightScheme to LightStatus, LightCardTone),
            Triple("dark", DarkScheme to DarkStatus, DarkCardTone),
        )
        for ((name, pair, tone) in cases) {
            val (scheme, status) = pair
            val backgrounds = listOf(scheme.background, scheme.surface, tone.top, tone.bottom)
            for (bg in backgrounds) {
                assertReadable("$name success", status.success, bg)
                assertReadable("$name warning", status.warning, bg)
                assertReadable("$name error", scheme.error, bg)
            }
        }
    }

    @Test
    fun theDimmedLightsCardKeepsItsTextReadable() {
        assertReadable("lights off ink", LightsPalette.InkDark, LightsPalette.RoomDark)
        assertReadable("lights off soft ink", LightsPalette.InkSoftDark, LightsPalette.RoomDark)
    }

    @Test
    fun theTabLabelsReadOnTheNavigationBar() {
        for ((name, scheme) in listOf("light" to LightScheme, "dark" to DarkScheme)) {
            val bar = scheme.surfaceContainer
            assertReadable("$name selected", scheme.primary, bar)
            assertReadable("$name unselected", scheme.onSurfaceVariant, bar)
        }
    }
}
