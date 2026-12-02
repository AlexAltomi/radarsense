package com.radarsense.app.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color

private val LocalStatusColors = staticCompositionLocalOf { LightStatus }
private val LocalCardTone = staticCompositionLocalOf { LightCardTone }
private val LocalDark = staticCompositionLocalOf { false }

/** Access to the colours that Material's scheme does not have. */
object RadarTheme {
    val status: StatusColors
        @Composable @ReadOnlyComposable get() = LocalStatusColors.current

    val cardTone: CardTone
        @Composable @ReadOnlyComposable get() = LocalCardTone.current

    val isDark: Boolean
        @Composable @ReadOnlyComposable get() = LocalDark.current

    /** The card border colour: the text colour at hairline strength. */
    val hairline: Color
        @Composable @ReadOnlyComposable get() = MaterialTheme.colorScheme.onSurface.copy(alpha = Hairline.alpha(LocalDark.current))
}

/**
 * Follows the phone's light or dark setting. The colours are fixed on purpose: Android's wallpaper-based
 * colours would change the look from phone to phone and could not be checked for contrast.
 */
@Composable
fun RadarSenseTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    CompositionLocalProvider(
        LocalStatusColors provides if (darkTheme) DarkStatus else LightStatus,
        LocalCardTone provides if (darkTheme) DarkCardTone else LightCardTone,
        LocalDark provides darkTheme,
    ) {
        MaterialTheme(
            colorScheme = if (darkTheme) DarkScheme else LightScheme,
            typography = Typography,
            content = content,
        )
    }
}
