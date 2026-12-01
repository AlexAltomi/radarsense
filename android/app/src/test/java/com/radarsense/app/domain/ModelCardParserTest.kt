package com.radarsense.app.domain

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelCardParserTest {
    private val valid = """
        {
          "version": "cnn-v1-e12",
          "model": "cnn-v1",
          "classes": ["none", "label1", "label2"],
          "validation": { "models": { "fp32": { "macro_f1": 0.93 } } }
        }
    """.trimIndent()

    @Test
    fun readsAValidCard() {
        val result = ModelCardParser.parse(valid) as ModelCardResult.Ok
        assertEquals("cnn-v1", result.info.name)
        assertEquals("cnn-v1-e12", result.info.version)
        assertEquals(listOf("none", "label1", "label2"), result.info.classes)
        assertEquals(0.93, result.info.validationMacroF1, 1e-9)
    }

    @Test
    fun readsTheRealCardInTheAssets() {
        // Unit tests run in the app module folder, so this path is relative to android/app.
        val result = ModelCardParser.parse(File("src/main/assets/model_card.json").readText())
        val info = (result as ModelCardResult.Ok).info
        assertEquals(ModelClasses.NAMES, info.classes)
        assertEquals("cnn-v1", info.name)
        assertTrue(info.validationMacroF1 in 0.0..1.0)
    }

    @Test
    fun aMissingFieldGivesAPlainMessageAndNoCrash() {
        val withoutVersion = valid.replace("\"version\": \"cnn-v1-e12\",", "")
        val result = ModelCardParser.parse(withoutVersion) as ModelCardResult.Unreadable
        assertTrue(result.message.contains("version"))

        val withoutF1 = valid.replace("\"macro_f1\": 0.93", "\"accuracy\": 0.93")
        assertTrue(ModelCardParser.parse(withoutF1) is ModelCardResult.Unreadable)

        val withoutClasses = valid.replace("\"classes\": [\"none\", \"label1\", \"label2\"],", "")
        assertTrue(ModelCardParser.parse(withoutClasses) is ModelCardResult.Unreadable)
    }

    @Test
    fun aVariantCardShowsTheScoreOfItsOwnFile() {
        val fp16 = valid
            .replace("\"version\": \"cnn-v1-e12\",", "\"version\": \"cnn-v1-e12-fp16\", \"variant\": \"fp16\",")
            .replace("{ \"fp32\": { \"macro_f1\": 0.93 } }", "{ \"fp32\": { \"macro_f1\": 0.93 }, \"fp16\": { \"macro_f1\": 0.92 } }")

        val info = (ModelCardParser.parse(fp16) as ModelCardResult.Ok).info

        assertEquals(0.92, info.validationMacroF1, 1e-9)
    }

    @Test
    fun anEmptyClassListIsUnreadable() {
        val empty = valid.replace("[\"none\", \"label1\", \"label2\"]", "[]")
        assertTrue(ModelCardParser.parse(empty) is ModelCardResult.Unreadable)
    }

    @Test
    fun brokenJsonGivesAPlainMessageAndNoCrash() {
        val result = ModelCardParser.parse("{ this is not json") as ModelCardResult.Unreadable
        assertTrue(result.message.isNotBlank())
        assertTrue(ModelCardParser.parse("") is ModelCardResult.Unreadable)
    }
}
