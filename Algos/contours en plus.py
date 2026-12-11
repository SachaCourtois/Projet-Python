
import os
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. PARAMETRES DU PROJET
# ==========================================

base_dir = os.path.dirname(os.path.abspath(__file__))

image1_path = os.path.join(base_dir, 'testphoto.jpeg')
image2_path = os.path.join(base_dir, 'table.jpg')

# Dimensions réelles du terrain (en mètres)
TERRAIN_LENGTH = 100.0
TERRAIN_WIDTH = 60.0

# ------------------------------------------
# PARAMETRES INTRINSEQUES DE LA CAMERA
# A REMPLACER PAR TES VALEURS DE CALIBRATION
# ------------------------------------------

fx = 1200.0
fy = 1200.0

# Centre optique de l'image
cx = 640.0
cy = 360.0

camera_matrix = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1]
], dtype=np.float64)

# Coefficients de distorsion
# A remplacer par ceux de ta calibration
dist_coeffs = np.zeros((5, 1), dtype=np.float64)


# ==========================================
# 2. COORDONNEES DES 4 COINS DU TERRAIN
# DANS TABLE.JPG (EN PIXELS)
# ==========================================

# ATTENTION : valeurs d'exemple à remplacer
# par les coordonnées réelles de ton image.

map_corners = np.float32([
    [100, 100],    # Haut gauche
    [900, 100],    # Haut droit
    [900, 580],    # Bas droit
    [100, 580]     # Bas gauche
]).reshape(-1, 1, 2)


# ==========================================
# 3. CHARGEMENT DES IMAGES
# ==========================================

img1 = cv.imread(image1_path)
img2 = cv.imread(image2_path)

if img1 is None or img2 is None:
    raise FileNotFoundError("Impossible de charger les images.")

img1_gray = cv.cvtColor(img1, cv.COLOR_BGR2GRAY)
img2_gray = cv.cvtColor(img2, cv.COLOR_BGR2GRAY)

print("Dimensions image 1 :", img1.shape)
print("Dimensions image 2 :", img2.shape)


# Vérification de la matrice caméra
if abs(cx - img1.shape[1] / 2) > img1.shape[1]:
    raise ValueError("Vérifie les paramètres intrinsèques de la caméra.")

if camera_matrix[0, 0] <= 0 or camera_matrix[1, 1] <= 0:
    raise ValueError("Valeurs fx et fy invalides.")


# ==========================================
# 4. DETECTION DES FEATURES ORB
# ==========================================

orb = cv.ORB_create(
    nfeatures=4000,
    scaleFactor=1.2,
    nlevels=8,
    edgeThreshold=20,
    fastThreshold=20
)

keypoints1, descriptors1 = orb.detectAndCompute(
    img1_gray, None
)

keypoints2, descriptors2 = orb.detectAndCompute(
    img2_gray, None
)

if descriptors1 is None or descriptors2 is None:
    raise ValueError("Aucun descripteur détecté.")

print("Points image 1 :", len(keypoints1))
print("Points image 2 :", len(keypoints2))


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
# 6. LOWE RATIO TEST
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

if len(good_matches) < 4:
    raise ValueError("Pas assez de correspondances.")


# ==========================================
# 7. RECUPERATION DES POINTS CORRESPONDANTS
# ==========================================

# Points dans la première image
src_pts = np.float32([
    keypoints1[m.queryIdx].pt
    for m in good_matches
]).reshape(-1, 1, 2)

# Points dans la deuxième image
dst_pts = np.float32([
    keypoints2[m.trainIdx].pt
    for m in good_matches
]).reshape(-1, 1, 2)


# ==========================================
# 8. FILTRAGE GEOMETRIQUE PAR HOMOGRAPHIE
# ==========================================

H, mask = cv.findHomography(
    src_pts,
    dst_pts,
    cv.RANSAC,
    3.0,
    maxIters=5000,
    confidence=0.995
)

if H is None or mask is None:
    raise ValueError("Homographie impossible à calculer.")

inlier_mask = mask.ravel().astype(bool)

src_inliers = src_pts[inlier_mask]
dst_inliers = dst_pts[inlier_mask]

inlier_matches = [
    m for m, keep in zip(good_matches, inlier_mask)
    if keep
]

print("Matches validés par homographie :", len(src_inliers))


# ==========================================
# 9. CONVERSION PIXELS DU PLAN -> METRES
# ==========================================

# Repère du terrain :
# X = longueur
# Y = largeur
# Z = hauteur

# On place l'origine en bas à gauche.
world_corners = np.float32([
    [0, TERRAIN_WIDTH],
    [TERRAIN_LENGTH, TERRAIN_WIDTH],
    [TERRAIN_LENGTH, 0],
    [0, 0]
]).reshape(-1, 1, 2)

# Transformation des pixels du plan vers les coordonnées réelles
map_to_world = cv.getPerspectiveTransform(
    map_corners.reshape(4, 2),
    world_corners.reshape(4, 2)
)

# Conversion des points correspondants en mètres
world_points_2D = cv.perspectiveTransform(
    dst_inliers,
    map_to_world
)

# Création des coordonnées 3D
object_points = np.zeros(
    (len(world_points_2D), 3),
    dtype=np.float32
)

object_points[:, :2] = world_points_2D.reshape(-1, 2)

# Coordonnées des points dans la première photographie
image_points = src_inliers.reshape(-1, 2).astype(np.float32)

print("Nombre de points 3D disponibles :", len(object_points))


# ==========================================
# 10. ESTIMATION DE LA POSE AVEC SOLVEPnPRANSAC
# ==========================================

if len(object_points) < 4:
    raise ValueError("Pas assez de points pour solvePnP.")

success, rvec, tvec, pnp_inliers = cv.solvePnPRansac(
    object_points,
    image_points,
    camera_matrix,
    dist_coeffs,
    iterationsCount=2000,
    reprojectionError=5.0,
    confidence=0.99,
    flags=cv.SOLVEPNP_EPNP
)

if not success or pnp_inliers is None or len(pnp_inliers) < 4:
    raise ValueError("Estimation de pose impossible ou insuffisante.")

# Conservation des points validés par PnP
selected = pnp_inliers.ravel()

object_inliers = object_points[selected]
image_inliers = image_points[selected]

# Raffinement de la pose
success, rvec, tvec = cv.solvePnP(
    object_inliers,
    image_inliers,
    camera_matrix,
    dist_coeffs,
    rvec,
    tvec,
    useExtrinsicGuess=True,
    flags=cv.SOLVEPNP_ITERATIVE
)

if not success:
    raise ValueError("Raffinement de la pose impossible.")


# ==========================================
# 11. CALCUL DE LA POSITION DE LA CAMERA
# ==========================================

R, _ = cv.Rodrigues(rvec)

# Position de la caméra dans le repère du terrain
camera_position = -R.T @ tvec

camera_x = camera_position[0, 0]
camera_y = camera_position[1, 0]
camera_z = camera_position[2, 0]

print("\n========== POSITION DE LA CAMERA ==========")

print(f"X : {camera_x:.3f} mètres")
print(f"Y : {camera_y:.3f} mètres")
print(f"Z : {camera_z:.3f} mètres")

print("\n========== ORIENTATION DE LA CAMERA ==========")
print(R)

print("\nVecteur de rotation :")
print(rvec)

print("\nVecteur de translation :")
print(tvec)


# ==========================================
# 12. VERIFICATION DE LA REPROJECTION
# ==========================================

projected_points, _ = cv.projectPoints(
    object_inliers,
    rvec,
    tvec,
    camera_matrix,
    dist_coeffs
)

errors = np.linalg.norm(
    projected_points.reshape(-1, 2) - image_inliers,
    axis=1
)

mean_error = np.mean(errors)

print("\n========== PRECISION ==========")
print("Nombre d'inliers PnP :", len(selected))
print("Erreur moyenne de reprojection :", round(mean_error, 3), "pixels")


# ==========================================
# 13. AFFICHAGE DE LA POSITION SUR LE PLAN
# ==========================================

map_result = cv.cvtColor(
    img2_gray,
    cv.COLOR_GRAY2BGR
)

# Inversion de la transformation mètres -> pixels
world_to_map = np.linalg.inv(map_to_world)

# Projection de la position XY de la caméra sur le plan
camera_ground_position = np.array([
    [camera_x, camera_y]
], dtype=np.float32).reshape(-1, 1, 2)

camera_map_position = cv.perspectiveTransform(
    camera_ground_position,
    world_to_map
)

px, py = np.round(
    camera_map_position[0, 0]
).astype(int)

# Affichage uniquement si la projection est dans l'image
if 0 <= px < map_result.shape[1] and 0 <= py < map_result.shape[0]:

    cv.circle(
        map_result,
        (px, py),
        12,
        (0, 0, 255),
        -1,
        cv.LINE_AA
    )

    cv.putText(
        map_result,
        "Camera",
        (px + 15, py - 15),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
        cv.LINE_AA
    )


# ==========================================
# 14. AFFICHAGE DES RESULTATS
# ==========================================

plt.figure(figsize=(14, 8), dpi=150)

plt.imshow(
    cv.cvtColor(map_result, cv.COLOR_BGR2RGB)
)

plt.title("Position estimee de la camera sur le terrain")
plt.axis("off")

plt.tight_layout()
plt.show()


# ==========================================
# 15. AFFICHAGE DES MATCHES
# ==========================================

matching_result = cv.drawMatches(
    img1_gray,
    keypoints1,
    img2_gray,
    keypoints2,
    inlier_matches,
    None,
    matchColor=(0, 255, 0),
    flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

cv.namedWindow("Feature Matching", cv.WINDOW_NORMAL)
cv.imshow("Feature Matching", matching_result)

cv.namedWindow("Camera Position", cv.WINDOW_NORMAL)
cv.imshow("Camera Position", map_result)

cv.waitKey(0)
cv.destroyAllWindows()
