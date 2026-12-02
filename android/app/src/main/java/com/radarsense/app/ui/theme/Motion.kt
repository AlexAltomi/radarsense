package com.radarsense.app.ui.theme

import android.provider.Settings
import androidx.compose.animation.core.AnimationSpec
import androidx.compose.animation.core.snap
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.platform.LocalContext

/**
 * Reduced motion. When the phone has animations turned off (the animation scale is 0), the app changes at once:
 * no slide, no fade, no blur. People who turn animations off do it because movement is uncomfortable or distracting.
 */
object Motion {
    fun durationMillis(base: Int, reduced: Boolean): Int = if (reduced) 0 else base

    fun <T> spec(reduced: Boolean, spec: AnimationSpec<T>): AnimationSpec<T> = if (reduced) snap() else spec

    fun isReduced(animatorScale: Float): Boolean = animatorScale == 0f
}

/** True when the phone's animation scale is 0. Read when the screen is first drawn. */
@Composable
fun rememberReducedMotion(): Boolean {
    val context = LocalContext.current
    return remember(context) {
        Motion.isReduced(Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f))
    }
}
