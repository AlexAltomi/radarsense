package com.radarsense.app.ui.nav

import com.radarsense.app.ui.theme.rememberReducedMotion
import com.radarsense.app.ui.theme.Motion
import android.os.Build
import androidx.annotation.DrawableRes
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.EnterExitState
import androidx.compose.animation.core.animateDp
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.blur
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.radarsense.app.R

/**
 * The five screens of the app, in the order of the bar at the bottom. Every screen has an outline icon and a
 * selected icon with the same strokes plus a soft fill, so the shape does not jump when the tab changes.
 */
enum class Screen(val title: String, @DrawableRes val icon: Int, @DrawableRes val selectedIcon: Int) {
    Connect("Connect", R.drawable.ic_nav_connect, R.drawable.ic_nav_connect_selected),
    Live("Live", R.drawable.ic_nav_live, R.drawable.ic_nav_live_selected),
    Actions("Actions", R.drawable.ic_nav_actions, R.drawable.ic_nav_actions_selected),
    History("History", R.drawable.ic_nav_history, R.drawable.ic_nav_history_selected),
    Settings("Settings", R.drawable.ic_nav_settings, R.drawable.ic_nav_settings_selected),
}

private const val SWAP_MILLIS = 180

/** Blur only exists from Android 12 (API 31); below it the swap is a plain fade. */
internal fun blursIconSwap(sdk: Int = Build.VERSION.SDK_INT, reducedMotion: Boolean = false): Boolean =
    sdk >= Build.VERSION_CODES.S && !reducedMotion

/** The icon of one tab. When the tab is selected or deselected the two forms fade into each other, with a short blur. */
@Composable
private fun TabIcon(screen: Screen, selected: Boolean) {
    val reduced = rememberReducedMotion()
    val millis = Motion.durationMillis(SWAP_MILLIS, reduced)
    AnimatedContent(
        targetState = selected,
        transitionSpec = { fadeIn(tween(millis)) togetherWith fadeOut(tween(millis)) },
        label = "tabIcon",
    ) { isSelected ->
        val radius = transition.animateDp(
            transitionSpec = { tween<Dp>(millis) },
            label = "tabIconBlur",
        ) { state -> if (state == EnterExitState.Visible) 0.dp else 3.dp }
        Icon(
            painter = painterResource(if (isSelected) screen.selectedIcon else screen.icon),
            contentDescription = null,
            modifier = if (blursIconSwap(reducedMotion = reduced)) Modifier.blur(radius.value) else Modifier,
        )
    }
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
                icon = { TabIcon(screen, isSelected) },
                label = {
                    // Five labels share one row, so they stop growing at 1.3x and never wrap mid-word.
                    // Every other screen still scales to 200%.
                    val density = LocalDensity.current
                    CompositionLocalProvider(
                        LocalDensity provides Density(density.density, density.fontScale.coerceAtMost(MAX_BAR_FONT_SCALE)),
                    ) {
                        Text(
                            screen.title,
                            fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Normal,
                            maxLines = 1,
                            softWrap = false,
                        )
                    }
                },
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

/** Largest font scale the bottom bar labels follow; above this five labels no longer fit one row. */
internal const val MAX_BAR_FONT_SCALE = 1.3f
