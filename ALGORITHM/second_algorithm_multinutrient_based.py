import pandas as pd
import os


# ----------------------------
#      ALGORITHM SETTINGS
# ----------------------------
# These constants represent the FDA Daily Values used by the algorithm.

SODIUM_DAILY_VALUE = 2300
SATURATED_FAT_DAILY_VALUE = 20
ADDED_SUGARS_DAILY_VALUE = 50

# These weights establish the importance of each nutritional characteristic.
SODIUM_WEIGHT = 2
SATURATED_FAT_WEIGHT = 1
ADDED_SUGARS_WEIGHT = 1

RESULTS_FOLDER = "RESULTS"


# ----------------------------
#      NUTRIENT SCORING
# ----------------------------
# This function assigns points according to the percentage of Daily Value.
# A higher percentage receives a higher score.

def calculate_nutrient_score(percentage, weight):

    if percentage <= 5:
        return 0

    elif percentage < 20:
        return weight

    else:
        return weight * 2


# ----------------------------
#    PRODUCT CLASSIFICATION
# ----------------------------
# This function classifies products using their combined nutritional scores.

def classify_product(total_score):

    if total_score <= 2:
        return "Suitable"

    elif total_score <= 5:
        return "Moderate"

    else:
        return "Less Suitable"


# ----------------------------
#        ALGORITHM 2
#   MULTI-NUTRIENT ANALYSIS
# ----------------------------
# This algorithm evaluates sodium, saturated fats and added sugars together.

def run_algorithm_2(data):

    print("\nRunning Algorithm 2: Multi-Nutrient Classification...")

    # This creates a separate copy of the prepared dataset.
    results = data.copy()

    # These calculations determine the percentage of Daily Value for each nutrient.
    results["sodium_percentage"] = (
        results["sodium_per_serving"]
        / SODIUM_DAILY_VALUE
    ) * 100

    results["saturated_fat_percentage"] = (
        results["saturated_fat_per_serving"]
        / SATURATED_FAT_DAILY_VALUE
    ) * 100

    results["added_sugars_percentage"] = (
        results["added_sugars_per_serving"]
        / ADDED_SUGARS_DAILY_VALUE
    ) * 100

    # These functions assign individual nutrient scores using the defined weights.
    results["sodium_score"] = results[
        "sodium_percentage"
    ].apply(
        lambda value: calculate_nutrient_score(
            value,
            SODIUM_WEIGHT
        )
    )

    results["saturated_fat_score"] = results[
        "saturated_fat_percentage"
    ].apply(
        lambda value: calculate_nutrient_score(
            value,
            SATURATED_FAT_WEIGHT
        )
    )

    results["added_sugars_score"] = results[
        "added_sugars_percentage"
    ].apply(
        lambda value: calculate_nutrient_score(
            value,
            ADDED_SUGARS_WEIGHT
        )
    )

    # This combines the individual scores to produce an overall nutritional score.
    results["total_score"] = (
        results["sodium_score"]
        + results["saturated_fat_score"]
        + results["added_sugars_score"]
    )

    # This applies the final IF-THEN classification rules.
    results["classification"] = results[
        "total_score"
    ].apply(classify_product)

    # This explains the individual scores contributing to the final classification.
    def generate_explanation(row):

        return (
            f"Sodium: {row['sodium_score']} points; "
            f"Saturated fat: {row['saturated_fat_score']} points; "
            f"Added sugars: {row['added_sugars_score']} points. "
            f"Total: {row['total_score']} points."
        )

    results["explanation"] = results.apply(
        generate_explanation,
        axis=1
    )

    # These columns provide a complete breakdown of each product's evaluation.
    results = results[[
        "fdc_id",
        "description",
        "brand_owner",
        "serving_size",
        "serving_size_unit",
        "sodium_per_serving",
        "saturated_fat_per_serving",
        "added_sugars_per_serving",
        "sodium_percentage",
        "saturated_fat_percentage",
        "added_sugars_percentage",
        "sodium_score",
        "saturated_fat_score",
        "added_sugars_score",
        "total_score",
        "classification",
        "explanation"
    ]].copy()

    # This rounds the percentages to two decimal places.
    percentage_columns = [
        "sodium_percentage",
        "saturated_fat_percentage",
        "added_sugars_percentage"
    ]

    results[percentage_columns] = results[
        percentage_columns
    ].round(2)

    # This exports the product classifications into a CSV results table.
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    results.to_csv(
        os.path.join(
            RESULTS_FOLDER,
            "second_algorithm_product_results.csv"
        ),
        index=False
    )

    print("Algorithm 2 Has Finished Running.")

    return results