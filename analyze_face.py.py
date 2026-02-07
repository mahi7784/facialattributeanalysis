from deepface import DeepFace
import cv2
import matplotlib.pyplot as plt

# -------------------------------
# Load Image
# -------------------------------
image_path = "face.jpg"

img = cv2.imread(image_path)

if img is None:
    print("❌ Image not found. Check image path.")
    exit()

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# -------------------------------
# DeepFace Analysis
# -------------------------------
result = DeepFace.analyze(
    img_path=image_path,
    actions=["age", "gender", "race", "emotion"],
    enforce_detection=False
)

data = result[0]

# -------------------------------
# Print Results
# -------------------------------
print("\n===== FACE ANALYSIS RESULT =====")
print("Age:", data["age"])
print("Gender:", data["dominant_gender"])
print("Race:", data["dominant_race"])
print("Emotion:", data["dominant_emotion"])

# -------------------------------
# Show Image
# -------------------------------
plt.figure(figsize=(5, 5))
plt.imshow(img_rgb)
plt.title("Input Face Image")
plt.axis("off")
plt.show()

# -------------------------------
# Race Bar Chart
# -------------------------------
race_data = data["race"]

plt.figure(figsize=(8, 4))
plt.bar(race_data.keys(), race_data.values())
plt.title("Race Prediction Probability")
plt.ylabel("Confidence (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# -------------------------------
# Emotion Pie Chart
# -------------------------------
emotion_data = data["emotion"]

plt.figure(figsize=(6, 6))
plt.pie(
    emotion_data.values(),
    labels=emotion_data.keys(),
    autopct="%1.1f%%",
    startangle=140
)
plt.title("Emotion Distribution")
plt.show()
