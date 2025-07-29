import tensorflow as tf
from keras.layers import TFSMLayer
import numpy as np
from tensorflow.keras.preprocessing import image

# کلاس‌ها
classes = ['drawings', 'hentai', 'neutral', 'porn', 'sexy']

# لود مدل
model_layer = TFSMLayer("saved_model", call_endpoint="serving_default")

# آماده سازی تصویر
img_path = "images.jpeg"
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# پیش‌بینی
output = model_layer(img_array)

# استخراج پیش‌بینی‌ها
predictions = output["prediction"].numpy()

# چاپ همه کلاس‌ها و مقادیر
print("All classes probabilities:")
for cls, prob in zip(classes, predictions[0]):
    print(f"  {cls}: {prob:.4f}")

# پیدا کردن کلاس اصلی
predicted_index = np.argmax(predictions[0])
predicted_class = classes[predicted_index]
predicted_prob = predictions[0][predicted_index]

print("\n=========================")
print(f"Predicted class: {predicted_class}")
print(f"Probability: {predicted_prob:.4f}")
print("=========================")
