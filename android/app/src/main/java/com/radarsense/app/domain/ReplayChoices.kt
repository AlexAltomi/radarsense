package com.radarsense.app.domain

/** One entry of a dropdown: the [value] that is used and the [label] that is shown. */
data class Choice<T>(val value: T, val label: String)

/**
 * What the Connect screen offers for the replay server's "user" and "gesture" fields.
 *
 * The two user lists copy training/splits.json (train and val). The test users are left out on purpose, so the app
 * cannot replay them before the one-time test run of Week 11. tests/test_replay_choices.py compares these lists
 * with that file; keep the two `listOf(...)` lines in the plain form it reads.
 */
object ReplayChoices {
    const val ANY = "any"
    const val BACKGROUND = "background"

    val TRAINING_USERS: List<Int> = listOf(1, 2, 4, 6, 7, 8, 9, 11)
    val VALIDATION_USERS: List<Int> = listOf(3, 5)

    /** "any" first, then every cached user in number order, each marked with the split it belongs to. */
    val users: List<Choice<String>> = listOf(Choice(ANY, "Any (validation users)")) +
        (TRAINING_USERS.map { it to "training" } + VALIDATION_USERS.map { it to "validation" })
            .sortedBy { (number, _) -> number }
            .map { (number, split) -> Choice("user$number", "user$number ($split)") }

    /** "any", "background" (stretches with no gesture), then every gesture class of the model. */
    val gestures: List<Choice<String>> =
        listOf(Choice(ANY, "Any gesture"), Choice(BACKGROUND, "Background (no gesture)")) +
            ModelClasses.GESTURES.map { Choice(it, it) }
}
