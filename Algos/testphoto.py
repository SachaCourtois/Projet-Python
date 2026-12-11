
import os
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. CHARGEMENT DES IMAGES
# ==========================================

base_dir = os.path.dirname(os.path.abspath(__file__))

image1_path = os.path.join(base_dir, 'testphoto.jpeg')
image2_path = os.path.join(base_dir, 'table.jpg')

img1 = cv.imread(image1_path)
img2 = cv.imread(image2_path)

if img1 is None:
    raise FileNotFoundError(image1_path)

if img2 is None:
    raise FileNotFoundError(image2_path)


# ==========================================
# 2. CONVERSION EN NIVEAUX DE GRIS
# ==========================================

img1_gray = cv.cvtColor(img1, cv.COLOR_BGR2GRAY)
img2_gray = cv.cvtColor(img2, cv.COLOR_BGR2GRAY)


# ==========================================
# 3. REDIMENSIONNEMENT
# ==========================================

def resize_image(img, max_width=1600, max_height=1200):

    scale = min(
        max_width / img.shape[1],
        max_height / img.shape[0],
        1.0
    )

    if scale < 1.0:
        img = cv.resize(
            img,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv.INTER_AREA
        )

    return img


img1_small = resize_image(img1_gray)
img2_small = resize_image(img2_gray)


# ==========================================
# 4. DETECTION ORB
# ==========================================

orb = cv.ORB_create(
    nfeatures=4000,
    scaleFactor=1.2,
    nlevels=8,
    edgeThreshold=20,
    fastThreshold=20
)

keypoints1, descriptors1 = orb.detectAndCompute(
    img1_small, None
)

keypoints2, descriptors2 = orb.detectAndCompute(
    img2_small, None
)

print("Points image 1 :", len(keypoints1))
print("Points image 2 :", len(keypoints2))

if descriptors1 is None or descriptors2 is None:
    raise ValueError("Aucun descripteur détecté.")


# ==========================================
# 5. MATCHING AVEC KNN
# ==========================================

bf = cv.BFMatcher(
    cv.NORM_HAMMING,
    crossCheck=False
)

knn_matches = bf.knnMatch(
    descriptors1,
    descriptors2,
    k=2
)


# ==========================================
# 6. RATIO TEST DE LOWE
# ==========================================

good_matches = []

ratio_threshold = 0.75

for pair in knn_matches:

    if len(pair) < 2:
        continue

    m, n = pair

    if m.distance < ratio_threshold * n.distance:
        good_matches.append(m)

print("Matches après Lowe :", len(good_matches))


# ==========================================
# 7. FILTRAGE GEOMETRIQUE RANSAC
# ==========================================

if len(good_matches) < 4:
    raise ValueError(
        "Pas assez de correspondances pour calculer une homographie."
    )

src_pts = np.float32([
    keypoints1[m.queryIdx].pt
    for m in good_matches
]).reshape(-1, 1, 2)

dst_pts = np.float32([
    keypoints2[m.trainIdx].pt
    for m in good_matches
]).reshape(-1, 1, 2)

H, mask = cv.findHomography(
    src_pts,
    dst_pts,
    cv.RANSAC,
    3.0,
    maxIters=5000,
    confidence=0.995
)

if H is None or mask is None:
    raise ValueError("Impossible de calculer une homographie fiable.")

# Conserver uniquement les inliers
inlier_matches = [
    m for m, keep in zip(good_matches, mask.ravel())
    if keep
]

print("Matches après RANSAC :", len(inlier_matches))

inlier_ratio = len(inlier_matches) / len(good_matches)
print(
    "Taux de correspondances géométriquement cohérentes :",
    round(100 * inlier_ratio, 2),
    "%"
)

if len(inlier_matches) < 8 or inlier_ratio < 0.2:
    raise ValueError(
        "Correspondances trop faibles pour localiser la photo de manière fiable."
    )


# ==========================================
# 8. LOCALISATION SUR L'IMAGE DE REFERENCE
# ==========================================

query_height, query_width = img1_small.shape
query_corners = np.float32([
    [0, 0],
    [query_width - 1, 0],
    [query_width - 1, query_height - 1],
    [0, query_height - 1]
]).reshape(-1, 1, 2)

projected_corners = cv.perspectiveTransform(query_corners, H).reshape(-1, 2)
query_center = np.float32([[
    [query_width / 2, query_height / 2]
]])
projected_center = cv.perspectiveTransform(query_center, H).reshape(2)

if not np.isfinite(projected_corners).all() or not np.isfinite(projected_center).all():
    raise ValueError("La transformation calculée ne donne pas une position valide.")

reference_scale_x = img2_small.shape[1] / img2.shape[1]
reference_scale_y = img2_small.shape[0] / img2.shape[0]
center_x = projected_center[0] / reference_scale_x
center_y = projected_center[1] / reference_scale_y

# The theoretical table grid spans 0-3000 mm in x and 0-2000 mm in y.
# Its origin is at the lower-left, so table y increases upward.
table_width_mm = 3000
table_height_mm = 2000
table_x_mm = center_x * table_width_mm / img2.shape[1]
table_y_mm = (img2.shape[0] - center_y) * table_height_mm / img2.shape[0]

print(
    "Centre de la photo sur l'image de référence "
    f"(pixels) : x={center_x:.0f}, y={center_y:.0f}"
)
print(
    "Position estimée sur la grille théorique "
    f"(mm, origine en bas à gauche) : "
    f"x={table_x_mm:.0f}, y={table_y_mm:.0f}"
)

location_result = cv.cvtColor(img2_small, cv.COLOR_GRAY2BGR)
corner_points = np.round(projected_corners).astype(np.int32)
cv.polylines(
    location_result,
    [corner_points],
    isClosed=True,
    color=(0, 0, 255),
    thickness=5,
    lineType=cv.LINE_AA
)
cv.putText(
    location_result,
    f"Table coordinates: x={table_x_mm:.0f} mm, y={table_y_mm:.0f} mm",
    (30, 95),
    cv.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 0, 255),
    2,
    cv.LINE_AA
)
center_point = tuple(np.round(projected_center).astype(int))
cv.drawMarker(
    location_result,
    center_point,
    color=(0, 255, 0),
    markerType=cv.MARKER_CROSS,
    markerSize=30,
    thickness=5
)
cv.putText(
    location_result,
    f"Photo center: ({center_x:.0f}, {center_y:.0f}) px",
    (30, 55),
    cv.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 0, 255),
    2,
    cv.LINE_AA
)

location_path = os.path.join(base_dir, "location_result.png")
if not cv.imwrite(location_path, location_result):
    raise OSError(f"Impossible d'enregistrer l'image : {location_path}")
print("Localisation sauvegardée :", location_path)


# ==========================================
# 9. AFFICHAGE DES CORRESPONDANCES VALIDÉES
# ==========================================

matching_result = cv.drawMatches(
    img1_small,
    keypoints1,
    img2_small,
    keypoints2,
    inlier_matches,
    None,
    matchColor=(0, 255, 0),
    singlePointColor=None,
    flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)


# ==========================================
# 10. AGRANDISSEMENT
# ==========================================

matching_result = cv.resize(
    matching_result,
    None,
    fx=1.5,
    fy=1.5,
    interpolation=cv.INTER_CUBIC
)

# ==========================================
# 11. SAUVEGARDE
# ==========================================

output_path = os.path.join(
    base_dir,
    "feature_matching_final.png"
)

cv.imwrite(output_path, matching_result)

print("Image sauvegardée :", output_path)


# ==========================================
# 12. AFFICHAGE
# ==========================================

plt.figure(figsize=(20, 12), dpi=200)

plt.imshow(
    cv.cvtColor(matching_result, cv.COLOR_BGR2RGB)
)

plt.axis("off")
plt.title("ORB Feature Matching - Lowe + RANSAC")

plt.tight_layout()
plt.show()


# ==========================================
# 13. AFFICHAGE DES IMAGES
# ==========================================

cv.namedWindow("testphoto", cv.WINDOW_NORMAL)
cv.imshow("testphoto", img1)

cv.namedWindow("table", cv.WINDOW_NORMAL)
cv.imshow("table", img2)

cv.namedWindow("Matching Result", cv.WINDOW_NORMAL)
cv.imshow("Matching Result", matching_result)

cv.namedWindow("Estimated location", cv.WINDOW_NORMAL)
cv.imshow("Estimated location", location_result)

cv.waitKey(0)
cv.destroyAllWindows()
