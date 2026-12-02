package com.radarsense.app.ui.theme

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.unit.dp
import kotlin.math.max
import kotlin.math.min
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** The shared numbers behind radius, borders, tonal cards and edge fades. */
class DesignTokensTest {
    private fun contrast(a: Color, b: Color): Double {
        val la = a.luminance().toDouble()
        val lb = b.luminance().toDouble()
        return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)
    }

    @Test
    fun anInnerShapeIsOneCardRadiusMinusTheCardPadding() {
        assertEquals(8.dp, Radii.inner(Radii.Card, Radii.CardPadding))
        assertEquals(8.dp, Radii.InsideCard)
    }

    @Test
    fun anInnerRadiusNeverGoesNegative() {
        assertEquals(0.dp, Radii.inner(4.dp, 12.dp))
    }

    @Test
    fun theBorderIsAHairlineThatIsStrongerOnDark() {
        assertEquals(0.08f, Hairline.alpha(dark = false), 0f)
        assertEquals(0.12f, Hairline.alpha(dark = true), 0f)
    }

    @Test
    fun lightCardsGetDarkerDownwardAndDarkCardsGetLighterUpward() {
        assertTrue(LightCardTone.top.luminance() > LightCardTone.bottom.luminance())
        assertTrue(DarkCardTone.top.luminance() > DarkCardTone.bottom.luminance())
    }

    @Test
    fun darkCardsAreRaisedAboveTheBlackBackground() {
        assertTrue(DarkCardTone.bottom.luminance() > DarkScheme.background.luminance())
    }

    @Test
    fun textStaysReadableOnBothEndsOfEveryCardTone() {
        val cases = listOf(
            Triple("light", LightScheme, LightCardTone),
            Triple("dark", DarkScheme, DarkCardTone),
        )
        for ((name, scheme, tone) in cases) {
            for (end in listOf(tone.top, tone.bottom)) {
                assertTrue("$name onSurface", contrast(scheme.onSurface, end) >= 4.5)
                assertTrue("$name onSurfaceVariant", contrast(scheme.onSurfaceVariant, end) >= 4.5)
                assertTrue("$name primary", contrast(scheme.primary, end) >= 4.5)
            }
        }
    }

    @Test
    fun theEdgeFadeFitsInsideTheScreenPaddingSoNothingAtRestIsFaded() {
        assertTrue(Edges.FadeHeight <= Edges.ScreenPadding)
    }
}
