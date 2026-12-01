package com.radarsense.app

import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.radarsense.app.data.history.GestureDatabase
import com.radarsense.app.data.history.RoomGestureLog
import com.radarsense.app.data.ml.LiteRtGestureClassifier
import com.radarsense.app.data.model.FileModelStore
import com.radarsense.app.data.net.MetricsApi
import com.radarsense.app.data.net.ModelApi
import com.radarsense.app.data.settings.SettingsStore
import com.radarsense.app.data.settings.settingsDataStore
import com.radarsense.app.domain.ModelCardParser
import com.radarsense.app.domain.ModelCardResult
import com.radarsense.app.domain.ModelFiles
import com.radarsense.app.domain.ModelUpdater
import com.radarsense.app.domain.WindowDecoder
import com.radarsense.app.domain.deviceName
import java.io.File
import com.radarsense.app.ui.history.HistoryScreen
import com.radarsense.app.ui.history.HistoryViewModel
import com.radarsense.app.ui.actions.ActionsScreen
import com.radarsense.app.ui.settings.SettingsScreen
import com.radarsense.app.ui.settings.SettingsViewModel
import com.radarsense.app.ui.stream.ConnectScreen
import com.radarsense.app.ui.stream.LiveScreen
import com.radarsense.app.ui.stream.StreamViewModel
import com.radarsense.app.ui.theme.RadarSenseTheme

class MainActivity : ComponentActivity() {
    private val settingsStore by lazy { SettingsStore(applicationContext.settingsDataStore) }

    private val gestureLog by lazy { RoomGestureLog(GestureDatabase.get(applicationContext).events()) }

    private val modelStore by lazy { FileModelStore(File(applicationContext.filesDir, "models")) }

    /** The model that the app was installed with. */
    private fun bundledModel(): ModelFiles {
        val card = assets.open("model_card.json").bufferedReader().use { it.readText() }
        val version = (ModelCardParser.parse(card) as? ModelCardResult.Ok)?.info?.version ?: "unknown"
        val bytes = assets.open(LiteRtGestureClassifier.MODEL_ASSET).use { it.readBytes() }
        return ModelFiles(version, bytes, card)
    }

    /** The downloaded model if there is one, else the installed one. Reads files: not for the main thread. */
    private fun modelInUse(): ModelFiles = modelStore.active() ?: bundledModel()

    private val historyViewModel: HistoryViewModel by viewModels {
        viewModelFactory {
            initializer { HistoryViewModel(gestureLog) }
        }
    }

    private val streamViewModel: StreamViewModel by viewModels {
        viewModelFactory {
            initializer {
                // The model is loaded later, on the inference thread, when a stream starts.
                StreamViewModel(
                    classifierProvider = {
                        val model = modelInUse()
                        LiteRtGestureClassifier.fromBytes(model.bytes, model.version)
                    },
                    settingsProvider = settingsStore,
                    gestureLog = gestureLog,
                    metrics = MetricsApi(),
                    device = deviceName(Build.MANUFACTURER, Build.MODEL),
                )
            }
        }
    }

    private val settingsViewModel: SettingsViewModel by viewModels {
        viewModelFactory {
            initializer {
                SettingsViewModel(
                    store = settingsStore,
                    readModelCard = { modelInUse().cardJson },
                    updater = ModelUpdater(
                        remote = ModelApi(),
                        store = modelStore,
                        current = ::modelInUse,
                        loadCheck = { bytes ->
                            LiteRtGestureClassifier.fromBytes(bytes).use {
                                val prediction = it.classify(FloatArray(WindowDecoder.OUTPUT_SIZE))
                                require(prediction.confidence.isFinite()) { "The model gives no usable result." }
                            }
                        },
                    ),
                )
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            RadarSenseTheme {
                RadarSenseApp(streamViewModel, settingsViewModel, historyViewModel)
            }
        }
    }
}

private enum class Screen(val title: String) {
    Connect("Connect"), Live("Live"), Actions("Actions"), History("History"), Settings("Settings")
}

/** Five screens, switched by the row of buttons at the top. The row scrolls sideways on a narrow screen. */
@Composable
private fun RadarSenseApp(
    viewModel: StreamViewModel,
    settingsViewModel: SettingsViewModel,
    historyViewModel: HistoryViewModel,
) {
    var screen by rememberSaveable { mutableStateOf(Screen.Connect) }
    val state by viewModel.state.collectAsStateWithLifecycle()
    val actions by viewModel.actions.collectAsStateWithLifecycle()
    val settingsState by settingsViewModel.state.collectAsStateWithLifecycle()
    val historyState by historyViewModel.state.collectAsStateWithLifecycle()

    Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
        Column(Modifier.padding(innerPadding)) {
            Row(
                Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 16.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                for (s in Screen.entries) {
                    if (s == screen) {
                        Button(onClick = {}) { Text(s.title) }
                    } else {
                        OutlinedButton(onClick = { screen = s }) { Text(s.title) }
                    }
                }
            }
            when (screen) {
                Screen.Connect -> ConnectScreen(
                    state = state,
                    onServerUrlChange = viewModel::setServerUrl,
                    onUserChange = viewModel::setUser,
                    onGestureChange = viewModel::setGesture,
                    onStart = {
                        viewModel.start()
                        screen = Screen.Live
                    },
                    onStop = viewModel::stop,
                )
                Screen.Live -> LiveScreen(state = state, frames = viewModel.latestFrame)
                Screen.Actions -> ActionsScreen(state = actions)
                Screen.History -> HistoryScreen(
                    state = historyState,
                    onFilterChange = historyViewModel::setFilter,
                    onClear = historyViewModel::clear,
                )
                Screen.Settings -> SettingsScreen(
                    state = settingsState,
                    onServerUrlChange = settingsViewModel::onServerUrlChange,
                    onThresholdChange = settingsViewModel::onThresholdChange,
                    onCooldownChange = settingsViewModel::onCooldownChange,
                    onActionChange = settingsViewModel::onActionChange,
                    onSave = settingsViewModel::save,
                    onReset = settingsViewModel::resetToDefaults,
                    onCheckForUpdate = settingsViewModel::checkForUpdate,
                )
            }
        }
    }
}
