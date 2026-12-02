package com.radarsense.app.ui.nav

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test

class ScreenIconsTest {
    @Test
    fun everyScreenHasItsOwnOutlineAndSelectedIcon() {
        for (screen in Screen.entries) {
            assertNotEquals("${screen.title}: outline and selected must differ", screen.icon, screen.selectedIcon)
        }
        val all = Screen.entries.flatMap { listOf(it.icon, it.selectedIcon) }
        assertEquals("no icon is shared between screens", all.size, all.toSet().size)
    }
}
