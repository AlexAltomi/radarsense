package com.radarsense.app.ui.theme

import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/**
 * Corner radii. A shape inside a rounded card has the card's radius minus the card's padding, so the two curves
 * run side by side with an even gap instead of the inner corner looking pinched or loose.
 */
object Radii {
    val Card = 20.dp
    val CardPadding = 12.dp
    val Tile = 16.dp

    /** A shape that sits inside a card: the slide preview, the text fields. */
    val InsideCard = inner(Card, CardPadding)

    fun inner(outer: Dp, padding: Dp): Dp = (outer - padding).coerceAtLeast(0.dp)
}

/** The border of a card: a thin line in the text colour at low strength, so it works on any surface. */
object Hairline {
    val Width = 1.dp

    /** Dark surfaces need a little more strength than light ones for the edge to show. */
    fun alpha(dark: Boolean): Float = if (dark) 0.12f else 0.08f
}

/** Lists fade out over [FadeHeight] at the top and bottom. It is shorter than the screen padding, so at rest nothing is faded. */
object Edges {
    val FadeHeight = 12.dp
    val ScreenPadding = 16.dp
}
