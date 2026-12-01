package com.radarsense.app.domain

import com.radarsense.app.data.net.StreamProtocol

/** The settings the user can change. Everything here is checked by [SettingsValidation] before it is stored. */
data class AppSettings(
    val serverUrl: String = SettingsDefaults.SERVER_URL,
    val confidenceThreshold: Float = SettingsDefaults.THRESHOLD,
    val cooldownMs: Int = SettingsDefaults.COOLDOWN_MS,
    /** What each gesture does, keyed by class name. A gesture that is not in the map does nothing. */
    val actionMapping: Map<String, Action> = ActionDispatcher.DEFAULT_MAPPING,
) {
    /** A new detector with these settings. The "2 predictions in a row" rule is fixed in the detector itself. */
    fun newDetector(): GestureDetector = GestureDetector(confidenceThreshold, cooldownMs * NANOS_PER_MS)

    private companion object {
        const val NANOS_PER_MS = 1_000_000L
    }
}

/** The values used until the user changes something. The detector's own defaults stay the single source. */
object SettingsDefaults {
    const val SERVER_URL = StreamProtocol.DEFAULT_URL
    const val THRESHOLD = GestureDetector.DEFAULT_THRESHOLD
    const val COOLDOWN_MS = (GestureDetector.DEFAULT_COOLDOWN_NANOS / 1_000_000L).toInt()
}

/** The allowed range of each number. Both ends are allowed. */
object SettingsLimits {
    const val MIN_THRESHOLD = 0.5f
    const val MAX_THRESHOLD = 0.99f
    const val MIN_COOLDOWN_MS = 200
    const val MAX_COOLDOWN_MS = 2000
}

enum class SettingsField { ServerUrl, Threshold, Cooldown }

/** The result of checking one value: the good value, or a plain-text reason why it was refused. */
sealed interface Check<out T> {
    data class Ok<T>(val value: T) : Check<T>
    data class Bad(val message: String) : Check<Nothing>
}

/**
 * Checks settings values. Pure functions with no Android classes, so the unit tests run on the JVM.
 * The text versions are for what the user types; the typed versions are what the store uses before it writes.
 */
object SettingsValidation {
    fun serverUrl(text: String): Check<String> {
        val url = text.trim()
        val ok = (url.startsWith("ws://", ignoreCase = true) || url.startsWith("wss://", ignoreCase = true)) &&
            url.none { it.isWhitespace() } && url.substringAfter("://").isNotEmpty()
        return if (ok) Check.Ok(url) else Check.Bad("Enter a server address that starts with ws:// or wss://")
    }

    fun threshold(value: Float): Check<Float> =
        if (!value.isNaN() && value >= SettingsLimits.MIN_THRESHOLD && value <= SettingsLimits.MAX_THRESHOLD) {
            Check.Ok(value)
        } else {
            Check.Bad("Confidence must be between ${SettingsLimits.MIN_THRESHOLD} and ${SettingsLimits.MAX_THRESHOLD}")
        }

    fun threshold(text: String): Check<Float> {
        // A comma is accepted as the decimal sign, because many phone keyboards type one.
        val value = text.trim().replace(',', '.').toFloatOrNull()
            ?: return Check.Bad("Confidence must be a number, for example 0.8")
        return threshold(value)
    }

    fun cooldownMs(value: Int): Check<Int> =
        if (value in SettingsLimits.MIN_COOLDOWN_MS..SettingsLimits.MAX_COOLDOWN_MS) {
            Check.Ok(value)
        } else {
            Check.Bad(
                "Cooldown must be between ${SettingsLimits.MIN_COOLDOWN_MS} and ${SettingsLimits.MAX_COOLDOWN_MS} ms",
            )
        }

    fun cooldownMs(text: String): Check<Int> {
        val value = text.trim().toIntOrNull() ?: return Check.Bad("Cooldown must be a whole number of milliseconds")
        return cooldownMs(value)
    }

    /** Checks all three typed values. An empty map means everything is fine. */
    fun errors(settings: AppSettings): Map<SettingsField, String> = collect(
        serverUrl(settings.serverUrl),
        threshold(settings.confidenceThreshold),
        cooldownMs(settings.cooldownMs),
    )

    /** Reads the three text fields of the Settings screen. Every bad field gets its own message. */
    fun parse(urlText: String, thresholdText: String, cooldownText: String): ParsedSettings {
        val url = serverUrl(urlText)
        val threshold = threshold(thresholdText)
        val cooldown = cooldownMs(cooldownText)
        if (url is Check.Ok && threshold is Check.Ok && cooldown is Check.Ok) {
            return ParsedSettings.Valid(AppSettings(url.value, threshold.value, cooldown.value))
        }
        return ParsedSettings.Invalid(collect(url, threshold, cooldown))
    }

    private fun collect(url: Check<*>, threshold: Check<*>, cooldown: Check<*>): Map<SettingsField, String> =
        buildMap {
            (url as? Check.Bad)?.let { put(SettingsField.ServerUrl, it.message) }
            (threshold as? Check.Bad)?.let { put(SettingsField.Threshold, it.message) }
            (cooldown as? Check.Bad)?.let { put(SettingsField.Cooldown, it.message) }
        }
}

sealed interface ParsedSettings {
    data class Valid(val settings: AppSettings) : ParsedSettings
    data class Invalid(val errors: Map<SettingsField, String>) : ParsedSettings
}

/** Where the view model gets the settings from. A fake one is enough in tests. */
interface SettingsProvider {
    /** The settings as they are now. */
    suspend fun current(): AppSettings

    /** Keeps the server address for next time. A bad address is refused and nothing is stored. */
    suspend fun saveServerUrl(url: String): Check<String>
}

/** Always the defaults, and stores nothing. Used when no real store is given. */
object DefaultSettingsProvider : SettingsProvider {
    override suspend fun current(): AppSettings = AppSettings()
    override suspend fun saveServerUrl(url: String): Check<String> = SettingsValidation.serverUrl(url)
}
