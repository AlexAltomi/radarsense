package com.radarsense.app.ui.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import com.radarsense.app.ui.theme.Radii

/** A [RadarCard] with a small grey title. Shared by every screen. */
@Composable
fun InfoCard(
    title: String,
    modifier: Modifier = Modifier,
    color: Color? = null,
    titleColor: Color = MaterialTheme.colorScheme.onSurfaceVariant,
    content: @Composable ColumnScope.() -> Unit,
) {
    RadarCard(modifier = modifier, color = color) {
        Column(Modifier.padding(Radii.CardPadding), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(title, style = MaterialTheme.typography.labelMedium, color = titleColor)
            content()
        }
    }
}

/** The one style for every value inside a card, so that the cards read as one family. */
@Composable
fun Value(text: String, modifier: Modifier = Modifier, color: Color = Color.Unspecified) {
    Text(text, modifier = modifier, style = MaterialTheme.typography.titleMedium, color = color)
}

@Composable
fun Caption(text: String, modifier: Modifier = Modifier, color: Color = MaterialTheme.colorScheme.onSurfaceVariant) {
    Text(text, modifier = modifier, style = MaterialTheme.typography.bodySmall, color = color)
}
