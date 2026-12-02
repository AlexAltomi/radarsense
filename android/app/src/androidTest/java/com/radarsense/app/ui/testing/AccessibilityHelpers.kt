package com.radarsense.app.ui.testing

import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.junit4.ComposeTestRule
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.unit.Density
import org.junit.Assert.assertTrue

/** Draws [content] as if the phone's font size were set to [scale] (2f is the largest setting, 200%). */
@Composable
fun WithFontScale(scale: Float, content: @Composable () -> Unit) {
    val density = LocalDensity.current
    CompositionLocalProvider(LocalDensity provides Density(density.density, fontScale = scale), content = content)
}

/**
 * Every tappable thing on screen must have a touch area of at least 48 x 48 dp. The touch bounds already include the
 * extra area that Material adds around small controls, so this checks what a finger can really hit.
 */
fun ComposeTestRule.assertEveryTapTargetIs48dp(requireAny: Boolean = true) {
    val count = onAllNodes(hasClickAction()).fetchSemanticsNodes().size
    if (requireAny) assertTrue("expected something tappable on this screen", count > 0)
    for (i in 0 until count) {
        // A node scrolled out of view has no bounds, so bring it into view first. Fixed bars cannot scroll: that is fine.
        try {
            onAllNodes(hasClickAction())[i].performScrollTo()
        } catch (_: AssertionError) {
        }
        val node = onAllNodes(hasClickAction())[i].fetchSemanticsNode()
        val density = node.layoutInfo.density.density
        val bounds = node.touchBoundsInRoot
        val widthDp = bounds.width / density
        val heightDp = bounds.height / density
        val name = node.config.getOrNull(SemanticsProperties.Text)?.joinToString { it.text }
            ?: node.config.getOrNull(SemanticsProperties.ContentDescription)?.joinToString()
            ?: "node #$i"
        assertTrue("$name is %.1f x %.1f dp, below 48 x 48".format(widthDp, heightDp), widthDp >= 47.5f && heightDp >= 47.5f)
    }
}
