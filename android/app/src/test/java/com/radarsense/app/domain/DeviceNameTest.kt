package com.radarsense.app.domain

import org.junit.Assert.assertEquals
import org.junit.Test

class DeviceNameTest {
    @Test
    fun joinsMakerAndModel() {
        assertEquals("Google Pixel 8", deviceName("Google", "Pixel 8"))
    }

    @Test
    fun removesWhatTheServerRefuses() {
        assertEquals("Acme Phone X", deviceName("Acmeé", "Phone\n X"))
    }

    @Test
    fun cutsToSixtyFourCharacters() {
        assertEquals(64, deviceName("m".repeat(100), "model").length)
    }

    @Test
    fun nothingUsableIsUnknown() {
        assertEquals("unknown", deviceName(null, ""))
        assertEquals("unknown", deviceName("é", null))
    }
}
