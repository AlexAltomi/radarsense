package com.radarsense.app.ui.settings

import org.junit.Assert.assertTrue
import org.junit.Test

/** The dataset licence (CC BY 4.0) asks for credit to the authors, the licence and a link to the source. */
class DatasetCreditTest {
    @Test
    fun theCreditNamesTheAuthorsTheYearTheLicenceAndTheDoi() {
        for (needed in listOf(
            "Seifi", "Sukianto", "Carbonelli", "2025", "Frame-Labeled 60 GHz FMCW Radar Gesture Dataset",
            "CC BY 4.0", "10.5281/zenodo.15178095",
        )) {
            assertTrue("The credit should contain \"$needed\": $DATASET_CREDIT", needed in DATASET_CREDIT)
        }
    }
}
