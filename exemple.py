import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# -----------------------------
# 1️⃣ Données d'entrée (X) et sortie (y)
# -----------------------------
# Exemple : surface, nombre de chambres → prix
X = np.array([
    [50, 1],
    [60, 2],
    [80, 2],
    [100, 3],
    [120, 4]
])

y = np.array([150000, 180000, 210000, 240000, 300000])

# Sauvegarde des moyennes et écarts-types pour normalisation inverse
mean_X = np.mean(X, axis=0)
std_X = np.std(X, axis=0)

# Normalisation (très important pour le gradient descent)
X_norm = (X - mean_X) / std_X

# -----------------------------
# 2️⃣ Initialisation
# -----------------------------
n_samples, n_features = X.shape
w = np.zeros(n_features)
b = 0
alpha = 0.01   # learning rate
epochs = 1000  # nombre d'itérations
cost_history = []

# -----------------------------
# 3️⃣ Descente de gradient
# -----------------------------
for epoch in range(epochs):
    y_pred = np.dot(X_norm, w) + b

    # Calcul des gradients
    dw = (1 / n_samples) * np.dot(X_norm.T, (y_pred - y))
    db = (1 / n_samples) * np.sum(y_pred - y)

    # Mise à jour des poids
    w -= alpha * dw
    b -= alpha * db

    # Calcul du coût
    cost = np.mean((y_pred - y) ** 2)
    cost_history.append(cost)

    # Afficher tous les 100 pas
    if epoch % 100 == 0:
        print(f"Époque {epoch}, Coût = {cost:.2f}")

# -----------------------------
# 4️⃣ Résultat final
# -----------------------------
print("\nPoids finaux (w):", w)
print("Biais (b):", b)

# -----------------------------
# 5️⃣ Prédiction
# -----------------------------
area = 90
bedrooms = 3

X_test = np.array([area, bedrooms])
X_test_norm = (X_test - mean_X) / std_X
y_pred_test = np.dot(X_test_norm, w) + b

print(f"\nPrix prédit pour une maison de {area}m² avec {bedrooms} chambres : {y_pred_test:.2f}")

# -----------------------------
# 6️⃣ VISUALISATIONS
# -----------------------------

# (a) 📉 Courbe du coût
plt.figure(figsize=(8, 4))
plt.plot(range(epochs), cost_history, color='blue')
plt.title("Évolution du coût (Loss Curve)")
plt.xlabel("Itérations")
plt.ylabel("Coût (MSE)")
plt.grid(True)
plt.show()

# (b) 📊 Comparaison entre les vraies valeurs et les prédictions
y_pred_final = np.dot(X_norm, w) + b

plt.figure(figsize=(8, 5))
plt.scatter(y, y_pred_final, color='purple')
plt.plot([min(y), max(y)], [min(y), max(y)], color='red', linestyle='--', label="y = ŷ (parfait)")
plt.title("Vraies valeurs vs Prédictions")
plt.xlabel("Valeurs réelles")
plt.ylabel("Valeurs prédites")
plt.legend()
plt.grid(True)
plt.show()

# (c) 📈 Visualisation 3D (optionnelle)
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(X[:, 0], X[:, 1], y, color='blue', label='Données réelles')
ax.scatter(X[:, 0], X[:, 1], y_pred_final, color='red', label='Prédictions (modèle)')
ax.set_xlabel('Surface (m²)')
ax.set_ylabel('Chambres')
ax.set_zlabel('Prix')
ax.set_title("Régression linéaire multivariée : données vs prédictions")
ax.legend()
plt.show()
