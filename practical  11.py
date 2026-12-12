import pandas as pd
from google.colab import files

# Upload CSV file
uploaded = files.upload()

# Read uploaded CSV file automatically
filename = list(uploaded.keys())[0]
df = pd.read_csv(filename)

# Positive and negative words
positive_words = {
    "quick", "perfectly", "excellent", "helpful",
    "love", "early", "great"
}

negative_words = {
    "poor", "dull", "stopped", "broken",
    "slow", "unavailable"
}

# Sentiment analysis function
def sentiment_demo(sentence):
    words = set(
        str(sentence).lower().replace(".", "").replace(",", "").split()
    )

    score = len(words & positive_words) - len(words & negative_words)

    if score > 0:
        return "Positive"
    elif score < 0:
        return "Negative"
    else:
        return "Neutral"


# Construct prompt based on technique
def construct_prompt(row):
    role = row["Role"]
    task = row["Task"]
    text = row["Input_Text"]
    technique = row["Technique"]

    if technique == "Zero-Shot":
        return f"You are a {role}. {task}: {text}"

    elif technique == "One-Shot":
        return (
            f"You are a {role}. {task}. Example: "
            f"{row['Example_Input']} -> {row['Example_Output']}. "
            f"New input: {text}"
        )

    elif technique == "Few-Shot":
        return (
            f"You are a {role}. {task}. Examples: "
            "Excellent service -> Positive; "
            "Poor quality -> Negative. "
            f"New input: {text}"
        )

    else:
        return f"Act as a {role}. {task}: {text}"


# Display results
print("----- ROLE-BASED AND EXAMPLE-BASED PROMPTING -----")

for _, row in df.iterrows():

    prompt = construct_prompt(row)

    if "sentiment" in str(row["Task"]).lower():
        response = sentiment_demo(row["Input_Text"])

    elif "priority" in str(row["Task"]).lower():
        response = (
            "High"
            if "unavailable" in str(row["Input_Text"]).lower()
            else "Low"
        )

    else:
        response = (
            "Suggested rewrite: Please share the project file "
            "at your earliest convenience."
        )

    print(f"\nID: {row['Example_ID']} | Technique: {row['Technique']}")
    print("Constructed prompt:", prompt)
    print("Python demonstration response:", response)


print("\nDemonstration completed.")
print("Responses use predefined Python rules, not a live LLM.")
