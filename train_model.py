import numpy as np
import joblib
import cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def extract_features_from_rgb(rgb_list):
    """Generates a dataset with RGB, HSV, and YCrCb features."""
    features = []
    labels = []
    
    # Advanced Mapping: 0: Light, 1: Light-Medium, 2: Medium, 3: Medium-Dark, 4: Dark, 5: Deep
    base_tones = [
        ([255, 224, 189], 0), ([250, 215, 175], 0), ([240, 200, 150], 0),
        ([234, 192, 134], 1), ([225, 180, 120], 1), ([210, 160, 110], 1),
        ([210, 153, 108], 2), ([198, 134, 66], 2),  ([180, 120, 60], 2),
        ([160, 100, 45], 3),  ([141, 85, 36], 3),   ([118, 73, 38], 3),
        ([102, 51, 15], 4),   ([85, 40, 12], 4),    ([70, 30, 10], 4),
        ([62, 30, 11], 5),    ([45, 34, 30], 5),    ([38, 7, 1], 5)
    ]
    
    for base_rgb, label in base_tones:
        for _ in range(100): # Generate 100 variations per base tone using noise
            noise = np.random.randint(-15, 15, 3)
            rgb = np.clip(np.array(base_rgb) + noise, 0, 255).astype(np.uint8)
            
            # Convert to HSV and YCrCb for multi-channel depth
            pixel = np.uint8([[rgb]])
            hsv = cv2.cvtColor(pixel, cv2.COLOR_RGB2HSV)[0][0]
            ycrcb = cv2.cvtColor(pixel, cv2.COLOR_RGB2YCrCb)[0][0]
            
            # Feature vector: [R, G, B, H, S, V, Y, Cr, Cb]
            vector = np.concatenate((rgb, hsv, ycrcb))
            features.append(vector)
            labels.append(label)
            
    return np.array(features), np.array(labels)

print("Generating Multi-Channel Dataset...")
X, y = extract_features_from_rgb([])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Advanced Random Forest Classifier (V2)...")
model = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
model.fit(X_train, y_train)

preds = model.predict(X_test)
print(f"Validation Accuracy: {accuracy_score(y_test, preds) * 100:.2f}%")

# Save using Joblib (more efficient for NumPy-heavy trees)
joblib.dump(model, 'skin_tone_model.pkl')
print("Success! Advanced model saved as 'skin_tone_model.pkl'.")