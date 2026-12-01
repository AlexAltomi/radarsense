package com.radarsense.app.data.settings

import android.content.Context
import androidx.datastore.preferences.preferencesDataStore

/** The one DataStore file of the app. It must be created once per process, which this delegate takes care of. */
val Context.settingsDataStore by preferencesDataStore(name = "settings")
