package com.radarsense.app.data.settings

import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import com.radarsense.app.domain.Action
import com.radarsense.app.domain.ActionDispatcher
import com.radarsense.app.domain.AppSettings
import com.radarsense.app.domain.Check
import com.radarsense.app.domain.ModelClasses
import com.radarsense.app.domain.SettingsField
import com.radarsense.app.domain.SettingsProvider
import com.radarsense.app.domain.SettingsValidation
import java.io.IOException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map

/**
 * Keeps the settings on the phone with Jetpack DataStore. Values are checked before they are written; a bad value
 * is refused and the stored settings stay as they were. When a stored value is missing or out of range (for example
 * after a file was damaged), that one setting falls back to its default when read.
 *
 * It takes a plain DataStore, so a test can use a file in a temporary folder.
 */
class SettingsStore(private val dataStore: DataStore<Preferences>) : SettingsProvider {

    val settings: Flow<AppSettings> = dataStore.data
        .catch { e -> if (e is IOException) emit(emptyPreferences()) else throw e }
        .map { prefs -> read(prefs) }

    override suspend fun current(): AppSettings = settings.first()

    /** Stores all the settings, or none of them: if any value is bad, nothing is written and the errors come back. */
    suspend fun save(new: AppSettings): Map<SettingsField, String> {
        val errors = SettingsValidation.errors(new)
        if (errors.isNotEmpty()) return errors
        dataStore.edit { prefs ->
            prefs[URL_KEY] = new.serverUrl.trim()
            prefs[THRESHOLD_KEY] = new.confidenceThreshold
            prefs[COOLDOWN_KEY] = new.cooldownMs
            for (gesture in ModelClasses.GESTURES) {
                prefs[actionKey(gesture)] = new.actionMapping[gesture]?.name ?: NO_ACTION
            }
        }
        return emptyMap()
    }

    override suspend fun saveServerUrl(url: String): Check<String> {
        val checked = SettingsValidation.serverUrl(url)
        if (checked is Check.Ok) dataStore.edit { prefs -> prefs[URL_KEY] = checked.value }
        return checked
    }

    /** Puts every setting back to its default. */
    suspend fun reset() {
        dataStore.edit { it.clear() }
    }

    private fun read(prefs: Preferences): AppSettings {
        val defaults = AppSettings()
        val url = prefs[URL_KEY]?.let { (SettingsValidation.serverUrl(it) as? Check.Ok)?.value }
        val threshold = prefs[THRESHOLD_KEY]?.let { (SettingsValidation.threshold(it) as? Check.Ok)?.value }
        val cooldown = prefs[COOLDOWN_KEY]?.let { (SettingsValidation.cooldownMs(it) as? Check.Ok)?.value }
        return AppSettings(
            serverUrl = url ?: defaults.serverUrl,
            confidenceThreshold = threshold ?: defaults.confidenceThreshold,
            cooldownMs = cooldown ?: defaults.cooldownMs,
            actionMapping = readMapping(prefs),
        )
    }

    /** A gesture with no stored value, or an unknown one, keeps its default action. */
    private fun readMapping(prefs: Preferences): Map<String, Action> = buildMap {
        for (gesture in ModelClasses.GESTURES) {
            val stored = prefs[actionKey(gesture)]
            if (stored == NO_ACTION) continue
            val action = Action.entries.firstOrNull { it.name == stored } ?: ActionDispatcher.DEFAULT_MAPPING[gesture]
            if (action != null) put(gesture, action)
        }
    }

    private companion object {
        val URL_KEY = stringPreferencesKey("server_url")
        val THRESHOLD_KEY = floatPreferencesKey("confidence_threshold")
        val COOLDOWN_KEY = intPreferencesKey("cooldown_ms")

        /** Stored for a gesture that the user set to do nothing. */
        const val NO_ACTION = "nothing"

        fun actionKey(gesture: String) = stringPreferencesKey("action_$gesture")
    }
}
