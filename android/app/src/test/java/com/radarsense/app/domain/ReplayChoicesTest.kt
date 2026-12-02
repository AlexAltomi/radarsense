package com.radarsense.app.domain

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Test

class ReplayChoicesTest {
    @Test
    fun theUserListStartsWithAnyWhichMeansTheValidationUsers() {
        assertEquals(Choice("any", "Any (validation users)"), ReplayChoices.users.first())
    }

    @Test
    fun everyCachedUserIsListedInOrderAndMarkedTrainingOrValidation() {
        val listed = ReplayChoices.users.drop(1)
        assertEquals(
            listOf("user1", "user2", "user3", "user4", "user5", "user6", "user7", "user8", "user9", "user11"),
            listed.map { it.value },
        )
        assertEquals("user3 (validation)", listed.first { it.value == "user3" }.label)
        assertEquals("user5 (validation)", listed.first { it.value == "user5" }.label)
        assertEquals("user1 (training)", listed.first { it.value == "user1" }.label)
        assertEquals("user11 (training)", listed.first { it.value == "user11" }.label)
    }

    @Test
    fun noTestUserCanBeChosen() {
        val values = ReplayChoices.users.map { it.value }
        assertFalse("user10" in values)
        assertFalse("user12" in values)
    }

    @Test
    fun gesturesAreAnyThenBackgroundThenEveryGestureClass() {
        assertEquals(
            listOf("any", "background", "label1", "label2", "label3", "label6", "label7"),
            ReplayChoices.gestures.map { it.value },
        )
        assertEquals(ModelClasses.GESTURES, ReplayChoices.gestures.drop(2).map { it.value })
        assertEquals("Any gesture", ReplayChoices.gestures[0].label)
        assertEquals("Background (no gesture)", ReplayChoices.gestures[1].label)
    }
}
