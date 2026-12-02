package com.radarsense.app.ui.nav

import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.List
import androidx.compose.material.icons.filled.Build
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight

/** The five screens of the app, in the order of the bar at the bottom. */
enum class Screen(val title: String, val icon: ImageVector) {
    Connect("Connect", Icons.Default.Share),
    Live("Live", Icons.Default.PlayArrow),
    Actions("Actions", Icons.Default.Build),
    History("History", Icons.AutoMirrored.Filled.List),
    Settings("Settings", Icons.Default.Settings),
}

/**
 * The tab bar. The current screen shows in the accent colour and in bold, so the colour is not the only sign.
 * All five items share the width, so none can fall off a narrow screen.
 */
@Composable
fun AppNavigationBar(selected: Screen, onSelect: (Screen) -> Unit, modifier: Modifier = Modifier) {
    NavigationBar(modifier = modifier) {
        for (screen in Screen.entries) {
            val isSelected = screen == selected
            NavigationBarItem(
                selected = isSelected,
                onClick = { onSelect(screen) },
                icon = { Icon(screen.icon, contentDescription = null) },
                label = { Text(screen.title, fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Normal) },
                colors = NavigationBarItemDefaults.colors(
                    selectedIconColor = MaterialTheme.colorScheme.primary,
                    selectedTextColor = MaterialTheme.colorScheme.primary,
                    unselectedIconColor = MaterialTheme.colorScheme.onSurfaceVariant,
                    unselectedTextColor = MaterialTheme.colorScheme.onSurfaceVariant,
                    indicatorColor = Color.Transparent,
                ),
            )
        }
    }
}
