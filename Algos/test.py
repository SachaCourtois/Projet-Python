
import cv2
import numpy as np

# Load two images taken from the same position
img1 = cv2.imread("reference.jpg", cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread("test.jpg", cv2.IMREAD_GRAYSCALE)

# Convert to floating-point values
x = img1.astype(np.float32).flatten()
y = img2.astype(np.float32).flatten()

# Remove saturated and very dark pixels
mask = (x > 10) & (x < 245) & (y > 10) & (y < 245)
x = x[mask]
y = y[mask]

# Model A: y = x + b
b = np.mean(y - x)
error_add = np.mean((y - (x + b))**2)

# Model B: y = a*x
a = np.dot(x, y) / np.dot(x, x)
error_mult = np.mean((y - a*x)**2)

# Model C: y = a*x + b
a_aff, b_aff = np.polyfit(x, y, 1)
error_aff = np.mean((y - (a_aff*x + b_aff))**2)

print("Additive:", b, error_add)
print("Multiplicative:", a, error_mult)
print("Affine:", a_aff, b_aff, error_aff)
print("Best model:", "Additive" if error_add < error_mult and error_add < error_aff else "Multiplicative" if error_mult < error_aff else "Affine")