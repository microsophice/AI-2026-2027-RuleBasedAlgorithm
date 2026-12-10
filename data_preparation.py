import pandas as pd
import os
import re


# ----------------------------
#         FILE PATHS
# ----------------------------
# These paths identify the USDA CSV files and the folder used to store results.

DATA_FOLDER = "DATASET"
RESULTS_FOLDER = "RESULTS"

FOOD_FILE = os.path.join(DATA_FOLDER, "food.csv")
BRANDED_FILE = os.path.join(DATA_FOLDER, "branded_food.csv")
FOOD_NUTRIENT_FILE = os.path.join(DATA_FOLDER, "food_nutrient.csv")
NUTRIENT_FILE = os.path.join(DATA_FOLDER, "nutrient.csv")


# ----------------------------
#    NUTRIENT IDENTIFICATION
# ----------------------------
# These names identify the three nutritional characteristics required for the research.

def identify_nutrient(name):

    name = re.sub(r"[^a-z]", "", str(name).lower())

    if name == "sodium" or name == "sodiumna":
        return "sodium"

    elif name in [
        "fattyacidstotalsaturated",
        "saturatedfat"
    ]:
        return "saturated_fat"

    elif name in [
        "sugarsadded",
        "addedsugars"
    ]:
        return "added_sugars"

    return None


# ----------------------------
#    UNIT STANDARDISATION
# ----------------------------
# This function converts nutrient values into mg for sodium and g for the other nutrients.

def standardise_amount(amount, unit, category):

    if pd.isna(amount) or pd.isna(unit):
        return None

    unit = str(unit).strip().lower()

    if category == "sodium":

        if unit in ["mg", "milligram", "milligrams"]:
            return amount

        elif unit in ["g", "gram", "grams"]:
            return amount * 1000

    else:

        if unit in ["g", "gram", "grams"]:
            return amount

        elif unit in ["mg", "milligram", "milligrams"]:
            return amount / 1000

    return None


# ----------------------------
#       DATASET LOADING
# ----------------------------
# This function loads the product information and nutritional measurements from USDA.

def load_dataset():

    print("\nLoading USDA FoodData Central...")

    # This creates the results folder if it does not already exist.
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    # This loads the food descriptions using their unique USDA identifiers.
    food = pd.read_csv(
        FOOD_FILE,
        usecols=["fdc_id", "description"],
        low_memory=False
    )

    # These are the product details required from the branded food file.
    required_columns = [
        "fdc_id",
        "brand_owner",
        "serving_size",
        "serving_size_unit"
    ]

    # This loads only the required columns instead of the entire branded dataset.
    branded = pd.read_csv(
        BRANDED_FILE,
        usecols=lambda column: (
            column in required_columns
            or column == "market_country"
        ),
        low_memory=False
    )

    for column in required_columns:
        if column not in branded.columns:
            raise ValueError(
                f"Missing column in branded_food.csv: {column}"
            )

    # These records use US market labelling so the US Daily Values
    # applied by this research are appropriate.
    if "market_country" in branded.columns:

        market = branded["market_country"].astype(str).str.strip().str.lower()

        us_products = market.isin([
            "united states",
            "us",
            "usa"
        ])

        if us_products.any():
            branded = branded[us_products].copy()

        else:
            raise ValueError(
                "No United States market products were found. "
                "Check market_country before applying US Daily Values."
            )

    # This removes duplicate product identifiers before joining the files.
    branded = branded.drop_duplicates(
        subset="fdc_id"
    )

    # This joins each product to its corresponding food description.
    products = branded.merge(
        food,
        on="fdc_id",
        how="left"
    )

    products["serving_size"] = pd.to_numeric(
        products["serving_size"],
        errors="coerce"
    )

    products["serving_size_unit"] = (
        products["serving_size_unit"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Only gram and millilitre serving sizes are accepted.
    # This ensures that the conversion uses a consistent measurement basis.
    products = products[
        products["serving_size"].notna()
        & (products["serving_size"] > 0)
        & products["serving_size_unit"].isin(["g", "ml"])
    ].copy()

    # This loads the USDA nutrient names and their measurement units.
    nutrient_info = pd.read_csv(
        NUTRIENT_FILE,
        usecols=["id", "name", "unit_name"]
    )

    # This identifies the three nutrients used by the research.
    nutrient_info["category"] = nutrient_info[
        "name"
    ].apply(identify_nutrient)

    nutrient_info = nutrient_info.dropna(
        subset=["category"]
    )

    if nutrient_info.empty:
        raise ValueError(
            "The three required nutrients could not be identified."
        )

    # This stores the product and nutrient identifiers for filtering.
    branded_ids = set(products["fdc_id"])
    nutrient_ids = set(nutrient_info["id"])

    # This reads the large USDA nutritional file in smaller chunks.
    # Chunking reduces the amount of memory required.
    nutrient_chunks = []

    for chunk in pd.read_csv(
        FOOD_NUTRIENT_FILE,
        usecols=["fdc_id", "nutrient_id", "amount"],
        chunksize=250000,
        low_memory=False
    ):

        # Only the selected branded products and research nutrients are retained.
        filtered = chunk[
            chunk["fdc_id"].isin(branded_ids)
            & chunk["nutrient_id"].isin(nutrient_ids)
        ]

        if not filtered.empty:
            nutrient_chunks.append(filtered)

    if not nutrient_chunks:
        raise ValueError(
            "No matching nutritional records were found."
        )

    # This combines the selected nutrient records.
    nutrient_data = pd.concat(
        nutrient_chunks,
        ignore_index=True
    )

    # This connects each nutrient measurement to its nutrient name and unit.
    nutrient_data = nutrient_data.merge(
        nutrient_info[["id", "category", "unit_name"]],
        left_on="nutrient_id",
        right_on="id",
        how="left"
    )

    # This converts nutrient measurements into consistent units.
    nutrient_data["amount"] = pd.to_numeric(
        nutrient_data["amount"],
        errors="coerce"
    )

    nutrient_data["standard_amount"] = nutrient_data.apply(
        lambda row: standardise_amount(
            row["amount"],
            row["unit_name"],
            row["category"]
        ),
        axis=1
    )

    # This organises the three nutrient measurements into separate columns.
    # The median handles duplicate records without arbitrarily selecting one.
    nutrient_table = nutrient_data.pivot_table(
        index="fdc_id",
        columns="category",
        values="standard_amount",
        aggfunc="median"
    ).reset_index()

    nutrient_table.columns.name = None

    # This combines the product details and nutritional information.
    final_data = products.merge(
        nutrient_table,
        on="fdc_id",
        how="left"
    )

    # This calculates the nutrient amount for the labelled serving size.
    # USDA Branded Foods values are supplied per 100 g or 100 ml.
    for nutrient in ["sodium", "saturated_fat", "added_sugars"]:

        if nutrient not in final_data.columns:
            final_data[nutrient] = pd.NA

        final_data[f"{nutrient}_per_serving"] = (
            final_data[nutrient]
            * final_data["serving_size"]
            / 100
        )

    # This selects products containing all three required nutrient measurements.
    # Both algorithms will therefore evaluate the same products.
    complete_data = final_data.dropna(
        subset=[
            "sodium_per_serving",
            "saturated_fat_per_serving",
            "added_sugars_per_serving"
        ]
    ).copy()

    # This removes impossible negative nutrient measurements.
    nutrient_columns = [
        "sodium_per_serving",
        "saturated_fat_per_serving",
        "added_sugars_per_serving"
    ]

    complete_data = complete_data[
        (complete_data[nutrient_columns] >= 0).all(axis=1)
    ].copy()

    # This displays how much data was retained for the research.
    print("\nDATASET PREPARATION SUMMARY")
    print("-" * 40)
    print("Products Loaded:", len(final_data))
    print("Products with Complete Nutrients:", len(complete_data))
    print("Products Excluded:", len(final_data) - len(complete_data))

    if complete_data.empty:
        raise ValueError(
            "No products contain all three required nutrients."
        )

    return complete_data.reset_index(drop=True)