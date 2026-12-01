package com.radarsense.app.data.settings

import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import com.radarsense.app.domain.AppSettings
import com.radarsense.app.domain.Check
import com.radarsense.app.domain.SettingsField
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/** Uses a real DataStore on a file in a temporary folder. No Android classes are needed. */
class SettingsStoreTest {
    @get:Rule
    val folder = TemporaryFolder()

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    @After
    fun tearDown() {
        scope.cancel()
    }

    private fun newStore(name: String = "settings"): SettingsStore =
        SettingsStore(PreferenceDataStoreFactory.create(scope = scope) { folder.root.resolve("$name.preferences_pb") })

    @Test
    fun anEmptyStoreGivesTheDefaults() = runBlocking {
        assertEquals(AppSettings(), newStore().current())
    }

    @Test
    fun savedValuesComeBack() = runBlocking {
        val store = newStore()
        val new = AppSettings("ws://192.168.1.9:8001/ws/stream", 0.65f, 350)
        assertTrue(store.save(new).isEmpty())
        assertEquals(new, store.current())
    }

    @Test
    fun savedValuesSurviveANewStoreOnTheSameFile() = runBlocking {
        val new = AppSettings("ws://host/ws", 0.9f, 1500)
        assertTrue(newStore().save(new).isEmpty())
        scope.cancel() // closes the first store
        val second = SettingsStore(
            PreferenceDataStoreFactory.create(scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)) {
                folder.root.resolve("settings.preferences_pb")
            },
        )
        assertEquals(new, second.current())
    }

    @Test
    fun aBadThresholdIsRefusedAndNothingIsStored() = runBlocking {
        val store = newStore()
        val good = AppSettings("ws://host/ws", 0.7f, 400)
        store.save(good)

        val errors = store.save(good.copy(confidenceThreshold = 0.3f, cooldownMs = 500)) // only the threshold is bad
        assertEquals(setOf(SettingsField.Threshold), errors.keys)
        assertEquals("the earlier settings are untouched, also the valid cooldown", good, store.current())
    }

    @Test
    fun aBadCooldownIsRefusedAndNothingIsStored() = runBlocking {
        val store = newStore()
        val errors = store.save(AppSettings(cooldownMs = 5000))
        assertEquals(setOf(SettingsField.Cooldown), errors.keys)
        assertEquals(AppSettings(), store.current())
    }

    @Test
    fun aBadServerAddressIsRefusedAndNothingIsStored() = runBlocking {
        val store = newStore()
        assertTrue(store.saveServerUrl("http://wrong") is Check.Bad)
        assertTrue(store.save(AppSettings(serverUrl = "")).containsKey(SettingsField.ServerUrl))
        assertEquals(AppSettings(), store.current())
    }

    @Test
    fun theServerAddressCanBeSavedOnItsOwn() = runBlocking {
        val store = newStore()
        store.save(AppSettings("ws://host/ws", 0.7f, 400))
        assertEquals(Check.Ok("ws://other/ws"), store.saveServerUrl(" ws://other/ws "))
        assertEquals(AppSettings("ws://other/ws", 0.7f, 400), store.current())
    }

    @Test
    fun resetPutsTheDefaultsBack() = runBlocking {
        val store = newStore()
        store.save(AppSettings("ws://host/ws", 0.9f, 1000))
        store.reset()
        assertEquals(AppSettings(), store.current())
    }

}
