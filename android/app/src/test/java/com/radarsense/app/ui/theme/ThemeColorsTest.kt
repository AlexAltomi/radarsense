package com.radarsense.app.ui.theme

import androidx.compose.material3.ColorScheme
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.luminance
import kotlin.math.max
import kotlin.math.min
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The palette follows Apple's rules: neutral surfaces, one flat accent, colour only for meaning.
 * These tests keep the two promises that are easy to break by editing one hex value:
 * text and controls stay readable, and no surface drifts back to a tinted (lavender) grey.
 */
class ThemeColorsTest {
    private data class Palette(val name: String, val scheme: ColorScheme, val status: StatusColors)

    private val palettes = listOf(
        Palette("light", LightScheme, LightStatus),
        Palette("dark", DarkScheme, DarkStatus),
    )

    /** WCAG contrast ratio, from 1 (identical) to 21 (black on white). */
    private fun contrast(a: Color, b: Color): Double {
        val la = a.luminance().toDouble()
        val lb = b.luminance().toDouble()
        return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)
    }

    private fun spread(c: Color): Float = max(c.red, max(c.green, c.blue)) - min(c.red, min(c.green, c.blue))

    private fun check(minimum: Double, pairs: List<Triple<String, Color, Color>>, palette: Palette) {
        val failures = pairs.filter { (_, a, b) -> contrast(a, b) < minimum }
            .map { (label, a, b) -> "${palette.name} $label: %.2f".format(contrast(a, b)) }
        assertTrue("Contrast below $minimum:\n${failures.joinToString("\n")}", failures.isEmpty())
    }

    @Test
    fun textIsReadableOnEverySurfaceItIsUsedOn() {
        for (p in palettes) {
            val s = p.scheme
            check(
                4.5,
                listOf(
                    Triple("onBackground on background", s.onBackground, s.background),
                    Triple("onSurface on surface", s.onSurface, s.surface),
                    Triple("onSurface on background", s.onSurface, s.background),
                    Triple("onSurfaceVariant on surface", s.onSurfaceVariant, s.surface),
                    Triple("onSurfaceVariant on background", s.onSurfaceVariant, s.background),
                    Triple("onSurfaceVariant on surfaceContainer", s.onSurfaceVariant, s.surfaceContainer),
                    Triple("primary on background", s.primary, s.background),
                    Triple("primary on surface", s.primary, s.surface),
                    Triple("primary on surfaceContainer", s.primary, s.surfaceContainer),
                    Triple("onPrimary on primary", s.onPrimary, s.primary),
                    Triple("onSecondaryContainer on secondaryContainer", s.onSecondaryContainer, s.secondaryContainer),
                    Triple("onPrimaryContainer on primaryContainer", s.onPrimaryContainer, s.primaryContainer),
                    Triple("error on surface", s.error, s.surface),
                    Triple("error on background", s.error, s.background),
                    Triple("onError on error", s.onError, s.error),
                    Triple("onErrorContainer on errorContainer", s.onErrorContainer, s.errorContainer),
                    Triple("success on surface", p.status.success, s.surface),
                    Triple("success on background", p.status.success, s.background),
                    Triple("warning on surface", p.status.warning, s.surface),
                    Triple("warning on background", p.status.warning, s.background),
                ),
                p,
            )
        }
    }

    @Test
    fun fieldBordersAreVisibleAgainstTheirSurface() {
        for (p in palettes) {
            val s = p.scheme
            check(
                3.0,
                listOf(
                    Triple("outline on surface", s.outline, s.surface),
                    Triple("outline on background", s.outline, s.background),
                ),
                p,
            )
        }
    }

    @Test
    fun surfacesAreNeutralGreyWithNoColourTint() {
        // The Android template tints every surface lavender. Apple's greys differ by a few steps at most.
        val limit = 8f / 255f
        for (p in palettes) {
            val s = p.scheme
            val surfaces = mapOf(
                "background" to s.background,
                "surface" to s.surface,
                "surfaceVariant" to s.surfaceVariant,
                "surfaceContainerLowest" to s.surfaceContainerLowest,
                "surfaceContainerLow" to s.surfaceContainerLow,
                "surfaceContainer" to s.surfaceContainer,
                "surfaceContainerHigh" to s.surfaceContainerHigh,
                "surfaceContainerHighest" to s.surfaceContainerHighest,
            )
            val tinted = surfaces.filter { (_, c) -> spread(c) > limit }
            assertTrue("${p.name} surfaces with a colour tint: ${tinted.keys}", tinted.isEmpty())
        }
    }

    @Test
    fun theAccentIsTheOnlyHueInTheScheme() {
        // Secondary and tertiary roles are greys, so Material components cannot bring back a second colour.
        val limit = 8f / 255f
        for (p in palettes) {
            val s = p.scheme
            val roles = mapOf(
                "secondary" to s.secondary,
                "secondaryContainer" to s.secondaryContainer,
                "tertiary" to s.tertiary,
                "tertiaryContainer" to s.tertiaryContainer,
            )
            val coloured = roles.filter { (_, c) -> spread(c) > limit }
            assertTrue("${p.name} roles with a hue: ${coloured.keys}", coloured.isEmpty())
        }
    }
}
