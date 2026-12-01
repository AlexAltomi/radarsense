package com.radarsense.app.ui.settings

import androidx.datastore.preferences.core.PreferenceDataStoreFactory
import com.radarsense.app.data.settings.SettingsStore
import com.radarsense.app.domain.Action
import com.radarsense.app.domain.ActionDispatcher
import com.radarsense.app.domain.AppSettings
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/** The gesture-to-action part of the Settings screen, with a real store on a temporary file. */
@OptIn(ExperimentalCoroutinesApi::class)
class SettingsViewModelTest {
    @get:Rule
    val folder = TemporaryFolder()

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val store by lazy {
        SettingsStore(PreferenceDataStoreFactory.create(scope = scope) { folder.root.resolve("s.preferences_pb") })
    }

    @Before
    fun setUp() {
        Dispatchers.setMain(UnconfinedTestDispatcher())
    }

    @After
    fun tearDown() {
        scope.cancel()
        Dispatchers.resetMain()
    }

    private fun waitUntil(what: String, condition: () -> Boolean) {
        val deadline = System.nanoTime() + 5_000_000_000L
        while (!condition()) {
            if (System.nanoTime() > deadline) throw AssertionError("Timed out waiting for: $what")
            Thread.sleep(2)
        }
    }

    /** A view model that has finished reading the store. */
    private fun openScreen(): SettingsViewModel {
        val vm = SettingsViewModel(store, readModelCard = { error("no card") }, ioDispatcher = Dispatchers.Unconfined)
        waitUntil("stored settings shown") { vm.state.value.serverUrl.isNotEmpty() }
        return vm
    }

    private fun SettingsViewModel.saveAndWait() {
        save()
        waitUntil("saved") { state.value.message?.startsWith("Saved") == true }
    }

    @Test
    fun saveKeepsTheChosenMapping() = runBlocking {
        val vm = openScreen()
        vm.onActionChange("label2", Action.NextSlide)
        vm.onActionChange("label1", null) // "Nothing"
        val expected = ActionDispatcher.DEFAULT_MAPPING + ("label2" to Action.NextSlide) - "label1"
        assertEquals(expected, vm.state.value.actionMapping)

        vm.saveAndWait()

        assertEquals(expected, store.current().actionMapping)
        assertEquals(expected, vm.state.value.actionMapping)
    }

    @Test
    fun savingAnotherSettingDoesNotPutTheDefaultMappingBack() = runBlocking {
        val mapping = mapOf("label7" to Action.PlayPause)
        store.save(AppSettings(actionMapping = mapping))
        val vm = openScreen()

        vm.onCooldownChange("900")
        vm.saveAndWait()

        assertEquals(AppSettings(cooldownMs = 900, actionMapping = mapping), store.current())
    }

    @Test
    fun resetShowsAndStoresTheDefaultMapping() = runBlocking {
        store.save(AppSettings(actionMapping = emptyMap()))
        val vm = openScreen()
        assertEquals(emptyMap<String, Action>(), vm.state.value.actionMapping)

        vm.resetToDefaults()
        waitUntil("reset") { vm.state.value.message != null }

        assertEquals(ActionDispatcher.DEFAULT_MAPPING, vm.state.value.actionMapping)
        assertEquals(ActionDispatcher.DEFAULT_MAPPING, store.current().actionMapping)
    }
}
