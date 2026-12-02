package com.radarsense.app.ui.theme

import androidx.compose.animation.core.SnapSpec
import androidx.compose.animation.core.tween
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** With animations turned off on the phone, nothing in the app moves slowly. */
class MotionTest {
    @Test
    fun durationsAreKeptNormallyAndZeroWhenMotionIsReduced() {
        assertEquals(250, Motion.durationMillis(250, reduced = false))
        assertEquals(0, Motion.durationMillis(250, reduced = true))
    }

    @Test
    fun aSpecBecomesAnInstantChangeWhenMotionIsReduced() {
        assertTrue(Motion.spec(reduced = true, tween<Float>(250)) is SnapSpec)
        assertFalse(Motion.spec(reduced = false, tween<Float>(250)) is SnapSpec)
    }

    @Test
    fun theSystemScaleOfZeroMeansReducedMotion() {
        assertTrue(Motion.isReduced(animatorScale = 0f))
        assertFalse(Motion.isReduced(animatorScale = 1f))
        assertFalse(Motion.isReduced(animatorScale = 0.5f))
    }

    @Test
    fun theBlurOnTheIconSwapIsOffWhenMotionIsReduced() {
        assertFalse(com.radarsense.app.ui.nav.blursIconSwap(sdk = 37, reducedMotion = true))
        assertTrue(com.radarsense.app.ui.nav.blursIconSwap(sdk = 37, reducedMotion = false))
    }
}
