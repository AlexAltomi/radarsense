package com.radarsense.app.ui.theme

import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Immutable
import androidx.compose.ui.graphics.Color

/*
 * The palette follows Apple's rules: neutral grey surfaces, one flat accent colour, and colour only where it
 * carries meaning (right, wrong, waiting). There are no tinted greys. The only gradient is the card tone below:
 * one grey, a few percent lighter on one side, never a second hue. Every pair that holds text is checked for
 * contrast in ThemeColorsTest and DesignTokensTest.
 */

/**
 * A card's fill, top to bottom. The steps were computed in OKLCH (same hue and chroma, lightness moved by
 * 0.03 for light, +0.01 and -0.015 for dark) and stored as hex, because Compose has no OKLCH. In light mode the
 * card gets slightly darker downward; in dark mode it gets lighter upward, as if lit from above, which is how a
 * raised surface reads on black.
 */
@Immutable
data class CardTone(val top: Color, val bottom: Color)

internal val LightCardTone = CardTone(top = Color(0xFFFFFFFF), bottom = Color(0xFFF5F5F5))

internal val DarkCardTone = CardTone(top = Color(0xFF1E1E20), bottom = Color(0xFF19191B))

/** Colours for outcomes. Always shown together with a word or a symbol, never alone. */
@Immutable
data class StatusColors(val success: Color, val warning: Color)

internal val LightStatus = StatusColors(
    success = Color(0xFF1D7A33),
    warning = Color(0xFFB25000),
)

internal val DarkStatus = StatusColors(
    success = Color(0xFF30D158),
    warning = Color(0xFFFF9F0A),
)

internal val LightScheme = lightColorScheme(
    primary = Color(0xFF0066CC),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFD6E8FA),
    onPrimaryContainer = Color(0xFF004A99),
    secondary = Color(0xFF5A5A5E),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFE5E5EA),
    onSecondaryContainer = Color(0xFF1C1C1E),
    tertiary = Color(0xFF5A5A5E),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFE5E5EA),
    onTertiaryContainer = Color(0xFF1C1C1E),
    error = Color(0xFFD70015),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFDE7E9),
    onErrorContainer = Color(0xFF7A0010),
    background = Color(0xFFF2F2F7),
    onBackground = Color(0xFF1C1C1E),
    surface = Color(0xFFFFFFFF),
    onSurface = Color(0xFF1C1C1E),
    surfaceVariant = Color(0xFFE5E5EA),
    onSurfaceVariant = Color(0xFF5F5F63),
    surfaceTint = Color(0xFFFFFFFF),
    outline = Color(0xFF86868B),
    outlineVariant = Color(0xFFC6C6C8),
    surfaceContainerLowest = Color(0xFFFFFFFF),
    surfaceContainerLow = Color(0xFFFFFFFF),
    surfaceContainer = Color(0xFFF9F9F9),
    surfaceContainerHigh = Color(0xFFEFEFF4),
    surfaceContainerHighest = Color(0xFFE5E5EA),
)

internal val DarkScheme = darkColorScheme(
    primary = Color(0xFF0A84FF),
    onPrimary = Color(0xFF000000),
    primaryContainer = Color(0xFF0B3A6B),
    onPrimaryContainer = Color(0xFFCFE4FF),
    secondary = Color(0xFFAEAEB2),
    onSecondary = Color(0xFF000000),
    secondaryContainer = Color(0xFF2C2C2E),
    onSecondaryContainer = Color(0xFFF2F2F7),
    tertiary = Color(0xFFAEAEB2),
    onTertiary = Color(0xFF000000),
    tertiaryContainer = Color(0xFF2C2C2E),
    onTertiaryContainer = Color(0xFFF2F2F7),
    error = Color(0xFFFF453A),
    onError = Color(0xFF000000),
    errorContainer = Color(0xFF5C1A17),
    onErrorContainer = Color(0xFFFFD9D6),
    background = Color(0xFF000000),
    onBackground = Color(0xFFF2F2F7),
    surface = Color(0xFF1C1C1E),
    onSurface = Color(0xFFF2F2F7),
    surfaceVariant = Color(0xFF2C2C2E),
    onSurfaceVariant = Color(0xFFAEAEB2),
    surfaceTint = Color(0xFF1C1C1E),
    outline = Color(0xFF7C7C80),
    outlineVariant = Color(0xFF38383A),
    surfaceContainerLowest = Color(0xFF000000),
    surfaceContainerLow = Color(0xFF1C1C1E),
    surfaceContainer = Color(0xFF1C1C1E),
    surfaceContainerHigh = Color(0xFF2C2C2E),
    surfaceContainerHighest = Color(0xFF3A3A3C),
)
