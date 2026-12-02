package com.radarsense.app.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.radarsense.app.ui.theme.Hairline
import com.radarsense.app.ui.theme.Radii
import com.radarsense.app.ui.theme.RadarTheme

/**
 * The one card of the app. A soft tonal fill, a hairline edge, and depth that suits the theme: a shadow in light
 * mode, and in dark mode a lighter fill instead, because a shadow does not show on black. A [color] replaces the
 * tonal fill when a card has to carry a state of its own (the lights).
 */
@Composable
fun RadarCard(
    modifier: Modifier = Modifier,
    color: Color? = null,
    radius: Dp = Radii.Card,
    content: @Composable BoxScope.() -> Unit,
) {
    val shape = RoundedCornerShape(radius)
    val tone = RadarTheme.cardTone
    val fill = if (color != null) Modifier.background(color) else Modifier.background(Brush.verticalGradient(listOf(tone.top, tone.bottom)))
    Box(
        modifier
            .then(if (RadarTheme.isDark) Modifier else Modifier.shadow(3.dp, shape, clip = false))
            .clip(shape)
            .then(fill)
            .border(Hairline.Width, RadarTheme.hairline, shape),
    ) {
        CompositionLocalProvider(LocalContentColor provides MaterialTheme.colorScheme.onSurface) { content() }
    }
}
