package com.radarsense.app.domain

import org.json.JSONException
import org.json.JSONObject

/** The facts from model_card.json that the Settings screen shows. */
data class ModelCardInfo(
    val name: String,
    val version: String,
    val classes: List<String>,
    /** Macro-F1 on the validation users of the file the card describes: fp32, unless the card names a variant. */
    val validationMacroF1: Double,
)

sealed interface ModelCardResult {
    data class Ok(val info: ModelCardInfo) : ModelCardResult

    /** The card could not be read. [message] is plain text for the screen. */
    data class Unreadable(val message: String) : ModelCardResult
}

/** Reads the model card from its JSON text. No Android classes, so it runs in the JVM tests. Never throws. */
object ModelCardParser {
    fun parse(jsonText: String): ModelCardResult {
        val root = try {
            JSONObject(jsonText)
        } catch (e: JSONException) {
            return ModelCardResult.Unreadable("The model card is not valid JSON.")
        }
        return try {
            val classesJson = root.getJSONArray("classes")
            val classes = List(classesJson.length()) { classesJson.getString(it) }
            if (classes.isEmpty()) return ModelCardResult.Unreadable("The model card has an empty class list.")
            val f1 = root.getJSONObject("validation").getJSONObject("models").getJSONObject(root.optString("variant", "fp32"))
                .getDouble("macro_f1")
            ModelCardResult.Ok(ModelCardInfo(root.getString("model"), root.getString("version"), classes, f1))
        } catch (e: JSONException) {
            // The message of a JSONException names the missing field, for example: No value for version.
            ModelCardResult.Unreadable("The model card is missing something: ${e.message}")
        }
    }
}
