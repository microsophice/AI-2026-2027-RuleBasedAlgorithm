import pandas as pd
import os


# ----------------------------
#      ALGORITHM SETTINGS
# ----------------------------
# This constant represents the FDA Daily Value for sodium.
SODIUM_DAILY_VALUE = 2300

RESULTS_FOLDER = "RESULTS"


# ----------------------------
#    SODIUM CLASSIFICATION
# ----------------------------
# This function applies IF-THEN rules to determine the sodium category of a product.

def classify_sodium(percentage):

    if percentage <= 5:
        return "Low Sodium"

    elif percentage < 20:
        return "Moderate Sodium"

    else:
        return "High Sodium"


# ----------------------------
#        ALGORITHM 1
#    SODIUM-BASED ANALYSIS
# ----------------------------
# This algorithm evaluates products using sodium as the only nutritional characteristic.

def run_algorithm_1(data):

    print("\nRunning Algorithm 1: Sodium-Based Classification...")

    # This creates a separate copy of the prepared dataset.
    results = data.copy()

    # This calculates the percentage of the sodium Daily Value per serving.
    results["sodium_percentage"] = (
        results["sodium_per_serving"]
        / SODIUM_DAILY_VALUE
    ) * 100

    # This applies the sodium classification rules to every product.
    results["classification"] = results[
        "sodium_percentage"
    ].apply(classify_sodium)

    # This provides an explanation of the rule applied to each product.
    def generate_explanation(row):

        percentage = row["sodium_percentage"]

        if percentage <= 5:
            return "Sodium is 5% or less of the Daily Value."

        elif percentage < 20:
            return "Sodium is above 5% but below 20% of the Daily Value."

        else:
            return "Sodium is 20% or more of the Daily Value."

    results["explanation"] = results.apply(
        generate_explanation,
        axis=1
    )

    # This selects the columns required for the algorithm results table.
    results = results[[
        "fdc_id",
        "description",
        "brand_owner",
        "serving_size",
        "serving_size_unit",
        "sodium_per_serving",
        "sodium_percentage",
        "classification",
        "explanation"
    ]].copy()

    # This rounds the calculated percentages for easier interpretation.
    results["sodium_percentage"] = results[
        "sodium_percentage"
    ].round(2)

    # This creates the output CSV file containing individual product results.
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    results.to_csv(
        os.path.join(
            RESULTS_FOLDER,
            "first_algorithm_product_results.csv"
        ),
        index=False
    )

    print("Algorithm 1 Has Finished Running.")

    return results