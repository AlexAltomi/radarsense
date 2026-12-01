package com.radarsense.app.domain

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SettingsValidationTest {
    @Test
    fun defaultsAreTheCurrentDetectorValues() {
        val defaults = AppSettings()
        assertEquals(0.8f, defaults.confidenceThreshold, 0f)
        assertEquals(600, defaults.cooldownMs)
        assertEquals("ws://10.0.2.2:8001/ws/stream", defaults.serverUrl)
        assertTrue(SettingsValidation.errors(defaults).isEmpty())
    }

    @Test
    fun thresholdAcceptsBothEndsAndNothingOutside() {
        assertTrue(SettingsValidation.threshold(0.5f) is Check.Ok)
        assertTrue(SettingsValidation.threshold(0.99f) is Check.Ok)
        assertTrue(SettingsValidation.threshold(0.49f) is Check.Bad)
        assertTrue(SettingsValidation.threshold(0.995f) is Check.Bad)
        assertTrue(SettingsValidation.threshold(1.0f) is Check.Bad)
        assertTrue(SettingsValidation.threshold(Float.NaN) is Check.Bad)
    }

    @Test
    fun cooldownAcceptsBothEndsAndNothingOutside() {
        assertTrue(SettingsValidation.cooldownMs(200) is Check.Ok)
        assertTrue(SettingsValidation.cooldownMs(2000) is Check.Ok)
        assertTrue(SettingsValidation.cooldownMs(199) is Check.Bad)
        assertTrue(SettingsValidation.cooldownMs(2001) is Check.Bad)
        assertTrue(SettingsValidation.cooldownMs(-5) is Check.Bad)
    }

    @Test
    fun typedTextIsReadAndTrimmed() {
        assertEquals(Check.Ok(0.9f), SettingsValidation.threshold(" 0.9 "))
        assertEquals(Check.Ok(0.75f), SettingsValidation.threshold("0,75")) // a comma as the decimal sign
        assertEquals(Check.Ok(300), SettingsValidation.cooldownMs(" 300 "))
    }

    @Test
    fun textThatIsNotANumberGetsAPlainMessage() {
        val threshold = SettingsValidation.threshold("high") as Check.Bad
        assertTrue(threshold.message.contains("number"))
        assertTrue(SettingsValidation.threshold("") is Check.Bad)
        assertTrue(SettingsValidation.threshold("NaN") is Check.Bad)
        assertTrue(SettingsValidation.cooldownMs("0.5") is Check.Bad)
        assertTrue(SettingsValidation.cooldownMs("") is Check.Bad)
    }

    @Test
    fun outOfRangeMessagesNameTheLimits() {
        val threshold = SettingsValidation.threshold(0.2f) as Check.Bad
        assertTrue(threshold.message.contains("0.5") && threshold.message.contains("0.99"))
        val cooldown = SettingsValidation.cooldownMs(5000) as Check.Bad
        assertTrue(cooldown.message.contains("200") && cooldown.message.contains("2000"))
    }

    @Test
    fun serverUrlMustBeAWebSocketAddress() {
        assertEquals(Check.Ok("ws://10.0.2.2:8001/ws/stream"), SettingsValidation.serverUrl(" ws://10.0.2.2:8001/ws/stream "))
        assertTrue(SettingsValidation.serverUrl("wss://example.org/ws/stream") is Check.Ok)
        assertTrue(SettingsValidation.serverUrl("http://example.org") is Check.Bad)
        assertTrue(SettingsValidation.serverUrl("ws://") is Check.Bad)
        assertTrue(SettingsValidation.serverUrl("ws://has space") is Check.Bad)
        assertTrue(SettingsValidation.serverUrl("") is Check.Bad)
    }

    @Test
    fun parseGivesEachBadFieldItsOwnMessage() {
        val valid = SettingsValidation.parse("ws://host/ws", "0.7", "400")
        assertEquals(ParsedSettings.Valid(AppSettings("ws://host/ws", 0.7f, 400)), valid)

        val invalid = SettingsValidation.parse("host", "2", "abc") as ParsedSettings.Invalid
        assertEquals(setOf(SettingsField.ServerUrl, SettingsField.Threshold, SettingsField.Cooldown), invalid.errors.keys)

        val oneBad = SettingsValidation.parse("ws://host/ws", "0.7", "10") as ParsedSettings.Invalid
        assertEquals(setOf(SettingsField.Cooldown), oneBad.errors.keys)
    }
}
