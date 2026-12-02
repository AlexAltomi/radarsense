package com.radarsense.app.ui.nav

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class IconSwapTest {
    @Test
    fun blurIsUsedFromAndroid12Only() {
        assertFalse(blursIconSwap(26))
        assertFalse(blursIconSwap(30))
        assertTrue(blursIconSwap(31))
        assertTrue(blursIconSwap(37))
    }
}
