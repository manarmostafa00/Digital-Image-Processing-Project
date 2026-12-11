import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

#-------------------------------------
# Stage 1 : Image Acquisition
#-------------------------------------
# Create output folder
os.makedirs("outputs", exist_ok=True)

# 1. Read Original Image
image = cv2.imread("images/original.jpg")

if image is None:
    print("Error: Image not found!")
    exit()

# Convert BGR to RGB for displaying
original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 2. Convert Image to Grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 3. Display Original and Grayscale Images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(original)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/stage1_images.png")
plt.show()

# 4. Calculate and Display Histogram
plt.figure(figsize=(8, 5))

plt.hist(gray.ravel(), bins=256, range=[0, 256])

plt.title("Grayscale Image Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")
plt.grid()

plt.savefig("outputs/stage1_histogram.png")
plt.show()

# Save Grayscale Image
cv2.imwrite("outputs/grayscale.png", gray)

print("Stage 1 completed successfully!")


# ==========================================
# Stage 2: Image Enhancement
# ==========================================

# 1. Image Negative
negative = 255 - gray

cv2.imwrite("outputs/negative.png", negative)


# 2. Contrast Stretching
min_val = np.min(gray)
max_val = np.max(gray)

contrast_stretched = ((gray - min_val) / (max_val - min_val) * 255).astype(np.uint8)

cv2.imwrite("outputs/contrast_stretching.png", contrast_stretched)


# 3. Histogram Equalization
equalized = cv2.equalizeHist(gray)

cv2.imwrite("outputs/histogram_equalization.png", equalized)


# 4. Display Results
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Grayscale")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(negative, cmap="gray")
plt.title("Image Negative")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(contrast_stretched, cmap="gray")
plt.title("Contrast Stretching")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(equalized, cmap="gray")
plt.title("Histogram Equalization")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/stage2_enhancement.png")
plt.show()

print("Stage 2 completed successfully!")



# ==========================================
# Stage 3: Image Filtering & Noise Reduction
# ==========================================

# 1. Average Filter
average_filter = cv2.blur(gray, (5, 5))

# 2. Gaussian Filter
gaussian_filter = cv2.GaussianBlur(gray, (5, 5), 0)

# 3. Median Filter
median_filter = cv2.medianBlur(gray, 5)


# Save Results
cv2.imwrite("outputs/average_filter.png", average_filter)
cv2.imwrite("outputs/gaussian_filter.png", gaussian_filter)
cv2.imwrite("outputs/median_filter.png", median_filter)


# Display Results
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Grayscale")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(average_filter, cmap="gray")
plt.title("Average Filter")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(gaussian_filter, cmap="gray")
plt.title("Gaussian Filter")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(median_filter, cmap="gray")
plt.title("Median Filter")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/stage3_filtering.png")
plt.show()

print("Stage 3 completed successfully!")


# ==========================================
# Stage 4: Edge Detection & Feature Extraction
# ==========================================

# Use Gaussian filtered image to reduce noise
edge_input = gaussian_filter


# 1. Sobel Operator

sobel_x = cv2.Sobel(edge_input, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(edge_input, cv2.CV_64F, 0, 1, ksize=3)

sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)

sobel_edges = cv2.normalize(
    sobel_magnitude, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)


# 2. Prewitt Operator

prewitt_kernel_x = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1]
], dtype=np.float32)

prewitt_kernel_y = np.array([
    [-1, -1, -1],
    [ 0,  0,  0],
    [ 1,  1,  1]
], dtype=np.float32)

prewitt_x = cv2.filter2D(
    edge_input, cv2.CV_64F, prewitt_kernel_x
)

prewitt_y = cv2.filter2D(
    edge_input, cv2.CV_64F, prewitt_kernel_y
)

prewitt_magnitude = np.sqrt(prewitt_x**2 + prewitt_y**2)

prewitt_edges = cv2.normalize(
    prewitt_magnitude, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)


# 3. Laplacian Operator

laplacian = cv2.Laplacian(edge_input, cv2.CV_64F, ksize=3)

laplacian_edges = cv2.convertScaleAbs(laplacian)


# Save Results

cv2.imwrite("outputs/sobel_edges.png", sobel_edges)
cv2.imwrite("outputs/prewitt_edges.png", prewitt_edges)
cv2.imwrite("outputs/laplacian_edges.png", laplacian_edges)


# Display Results

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(edge_input, cmap="gray")
plt.title("Gaussian Smoothed Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(sobel_edges, cmap="gray")
plt.title("Sobel Edge Detection")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(prewitt_edges, cmap="gray")
plt.title("Prewitt Edge Detection")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(laplacian_edges, cmap="gray")
plt.title("Laplacian Edge Detection")
plt.axis("off")

plt.tight_layout()

plt.savefig("outputs/stage4_edge_detection.png")

plt.show()

print("Stage 4 completed successfully!")



# ==========================================
# Stage 5: Image Segmentation
# ==========================================

# 1. Apply Gaussian Blur before Thresholding
segmentation_input = cv2.GaussianBlur(gray, (5, 5), 0)


# 2. Symmetric Thresholding
threshold_value = 205

_, segmented_image = cv2.threshold(
    segmentation_input,
    threshold_value,
    255,
    cv2.THRESH_BINARY_INV
)


# 3. Save Segmentation Result
cv2.imwrite(
    "outputs/segmented_image.png",
    segmented_image
)


# 4. Display Original and Segmented Images

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(original)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(segmented_image, cmap="gray")
plt.title("Symmetric Thresholding")
plt.axis("off")

plt.tight_layout()

plt.savefig("outputs/stage5_segmentation.png")

plt.show()


# 5. Display Histogram with Threshold

plt.figure(figsize=(8, 5))

plt.hist(gray.ravel(), bins=256, range=[0, 256])

plt.axvline(
    threshold_value,
    color="red",
    linestyle="dashed",
    label=f"Threshold = {threshold_value}"
)

plt.title("Histogram with Threshold Value")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")
plt.legend()
plt.grid()

plt.savefig("outputs/stage5_threshold_histogram.png")

plt.show()

print("Stage 5 completed successfully!")



# ==========================================
# Stage 6: Morphological Processing
# ==========================================

# 1. Original Segmented Image
morphology_input = segmented_image.copy()


# 2. Define Structuring Element

kernel = np.ones((3, 3), np.uint8)


# Number of iterations
iterations = 2


# 3. Erosion

erosion = cv2.erode(
    morphology_input,
    kernel,
    iterations=iterations
)


# 4. Dilation

dilation = cv2.dilate(
    morphology_input,
    kernel,
    iterations=iterations
)


# 5. Opening = Erosion + Dilation

opening = cv2.morphologyEx(
    morphology_input,
    cv2.MORPH_OPEN,
    kernel,
    iterations=iterations
)


# 6. Closing = Dilation + Erosion

closing = cv2.morphologyEx(
    morphology_input,
    cv2.MORPH_CLOSE,
    kernel,
    iterations=iterations
)


# 7. Final Result = Opening + Closing

final_result = cv2.morphologyEx(
    opening,
    cv2.MORPH_CLOSE,
    kernel,
    iterations=iterations
)


# 8. Display All Results

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

images = [
    (morphology_input, "Original Segmentation"),
    (erosion, "Erosion"),
    (dilation, "Dilation"),
    (opening, "Opening"),
    (closing, "Closing"),
    (final_result, "Final Result")
]

for ax, (img, title) in zip(axes.flat, images):

    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")

fig.suptitle(
    "Stage 6: Morphological Processing",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    "outputs/stage6_morphology.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# 9. Compare Before and After

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(morphology_input, cmap="gray")
axes[0].set_title("Before Morphological Processing",
                  fontsize=13, fontweight="bold")
axes[0].axis("off")

axes[1].imshow(final_result, cmap="gray")
axes[1].set_title("After Morphological Processing",
                  fontsize=13, fontweight="bold")
axes[1].axis("off")

plt.tight_layout()

plt.savefig(
    "outputs/final_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# 10. Save Individual Results

cv2.imwrite("outputs/erosion.png", erosion)
cv2.imwrite("outputs/dilation.png", dilation)
cv2.imwrite("outputs/opening.png", opening)
cv2.imwrite("outputs/closing.png", closing)
cv2.imwrite("outputs/final_result.png", final_result)

print("Stage 6 completed successfully!")
