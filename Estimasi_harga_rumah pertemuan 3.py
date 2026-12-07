import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. MEMBACA DATASET EXCEL
# ============================================================

import pandas as pd

nama_file = "Estimasi_harga_rumah_100_baris.xlsx"

try:
    data = pd.read_excel(nama_file)
    print("File Excel berhasil dibaca!")
    print(data.head())

except Exception as e:
    print("Terjadi error:")
    print(e)

print("============================================")
print("     ESTIMASI HARGA RUMAH")
print("     NEURAL NETWORK SINGLE LAYER")
print("============================================")

print("\n5 Data Pertama:")
print(data.head())

print("\nJumlah data:", len(data))


# ============================================================
# 2. MENENTUKAN INPUT DAN OUTPUT
# ============================================================

# Input:
# X1 = Kamar
# X2 = Luas Tanah
# X3 = Luas Rumah
# X4 = Jarak Pusat Kota

X = data[
    [
        "Kamar",
        "Luas_Tanah_m2",
        "Luas_Rumah_m2",
        "Jarak_Pusat_Kota_km"
    ]
].values.astype(float)

# Output:
# Y = Harga Rumah

Y = data["Harga_Rumah_Juta"].values.astype(float).reshape(-1, 1)


# ============================================================
# 3. NORMALISASI DATA
# ============================================================

# Normalisasi Min-Max
X_min = X.min(axis=0)
X_max = X.max(axis=0)

X_norm = (X - X_min) / (X_max - X_min)

# Normalisasi output
Y_min = Y.min()
Y_max = Y.max()

Y_norm = (Y - Y_min) / (Y_max - Y_min)


# ============================================================
# 4. MEMBAGI DATA TRAINING DAN TESTING
# ============================================================

np.random.seed(42)

jumlah_data = len(X_norm)

indeks = np.random.permutation(jumlah_data)

jumlah_training = int(0.8 * jumlah_data)

indeks_training = indeks[:jumlah_training]
indeks_testing = indeks[jumlah_training:]

X_train = X_norm[indeks_training]
Y_train = Y_norm[indeks_training]

X_test = X_norm[indeks_testing]
Y_test = Y_norm[indeks_testing]

print("\n============================================")
print("PEMBAGIAN DATA")
print("============================================")

print("Data Training :", len(X_train))
print("Data Testing  :", len(X_test))


# ============================================================
# 5. INISIALISASI WEIGHT DAN BIAS
# ============================================================

jumlah_input = X_train.shape[1]

np.random.seed(42)

# Weight untuk 4 input
W = np.random.randn(jumlah_input, 1) * 0.01

# Bias
b = 0.0

# Learning rate
learning_rate = 0.01

# Jumlah epoch
epoch = 5000


# ============================================================
# 6. FUNGSI AKTIVASI
# ============================================================

# Karena masalahnya adalah regresi harga rumah,
# digunakan aktivasi linear.

def aktivasi_linear(z):
    return z


# ============================================================
# 7. PROSES NEURAL NETWORK SINGLE LAYER
# ============================================================

riwayat_error = []

for i in range(epoch):

    # -----------------------------
    # Forward Propagation
    # -----------------------------

    Z = np.dot(X_train, W) + b

    Y_pred = aktivasi_linear(Z)


    # -----------------------------
    # Menghitung Error
    # -----------------------------

    error = Y_pred - Y_train

    mse = np.mean(error ** 2)

    riwayat_error.append(mse)


    # -----------------------------
    # Backpropagation
    # -----------------------------

    jumlah_data_train = len(X_train)

    dW = (2 / jumlah_data_train) * np.dot(
        X_train.T,
        error
    )

    db = (2 / jumlah_data_train) * np.sum(error)


    # -----------------------------
    # Update Weight dan Bias
    # -----------------------------

    W = W - learning_rate * dW

    b = b - learning_rate * db


# ============================================================
# 8. MENAMPILKAN HASIL TRAINING
# ============================================================

print("\n============================================")
print("HASIL TRAINING")
print("============================================")

print("Weight:")
print(W)

print("\nBias:")
print(b)

print("\nError akhir:")
print(riwayat_error[-1])


# ============================================================
# 9. PREDIKSI DATA TESTING
# ============================================================

Y_pred_test_norm = np.dot(X_test, W) + b


# Mengembalikan hasil ke harga asli
Y_pred_test = (
    Y_pred_test_norm * (Y_max - Y_min)
) + Y_min


Y_test_asli = (
    Y_test * (Y_max - Y_min)
) + Y_min

Y_pred_test = (
    Y_pred_test_norm * (Y_max - Y_min)
) + Y_min

Y_test_asli = (
    Y_test * (Y_max - Y_min)
) + Y_min

# ============================================================
# 10. EVALUASI MODEL
# ============================================================

# Mengubah array menjadi 1 dimensi
y_actual = Y_test_asli.flatten()
y_pred = Y_pred_test.flatten()

# MAE
mae = np.mean(np.abs(y_actual - y_pred))

# MSE
mse = np.mean((y_actual - y_pred) ** 2)

# RMSE
rmse = np.sqrt(mse)

# R-Squared
ss_res = np.sum((y_actual - y_pred) ** 2)
ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)

r2 = 1 - (ss_res / ss_tot)


# Menampilkan hasil evaluasi
print("\n============================================")
print("           HASIL EVALUASI MODEL")
print("============================================")

print(f"MAE  : {mae:.2f} juta rupiah")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f} juta rupiah")
print(f"R²   : {r2:.4f}")

print("============================================")

# ============================================================
# 11. MENGHITUNG MSE DAN RMSE
# ============================================================

mse_test = np.mean(
    (Y_pred_test - Y_test_asli) ** 2
)

rmse_test = np.sqrt(mse_test)


print("\n============================================")
print("HASIL PENGUJIAN")
print("============================================")

print("MSE  :", mse_test)
print("RMSE :", rmse_test)


# ============================================================
# 12. MENAMPILKAN HASIL PREDIKSI
# ============================================================

print("\n============================================")
print("HASIL PREDIKSI DATA TESTING")
print("============================================")

for i in range(len(Y_test_asli)):

    harga_asli = Y_test_asli[i][0]
    harga_prediksi = Y_pred_test[i][0]

    print(
        f"Data {i+1:2d} | "
        f"Harga Asli: Rp {harga_asli:.2f} juta | "
        f"Prediksi: Rp {harga_prediksi:.2f} juta"
    )


# ============================================================
# 13. GRAFIK ERROR TRAINING
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(riwayat_error)

plt.title(
    "Grafik Error Training Neural Network Single Layer"
)

plt.xlabel("Epoch")
plt.ylabel("MSE")

plt.grid(True)

plt.show()


# ============================================================
# 14. GRAFIK HARGA ASLI VS PREDIKSI
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    Y_test_asli,
    label="Harga Asli",
    marker="o"
)

plt.plot(
    Y_pred_test,
    label="Harga Prediksi",
    marker="x"
)

plt.title(
    "Perbandingan Harga Asli dan Harga Prediksi"
)

plt.xlabel("Data Testing")
plt.ylabel("Harga Rumah (Juta Rupiah)")

plt.legend()

plt.grid(True)

plt.show()


# ============================================================
# 15. ESTIMASI HARGA RUMAH BARU
# ============================================================

print("\n============================================")
print("ESTIMASI HARGA RUMAH BARU")
print("============================================")

print("Masukkan data rumah yang ingin diprediksi.")

kamar_baru = float(
    input("Jumlah kamar       : ")
)

luas_tanah_baru = float(
    input("Luas tanah (m2)    : ")
)

luas_rumah_baru = float(
    input("Luas rumah (m2)    : ")
)

jarak_baru = float(
    input("Jarak pusat kota (km): ")
)


# Membuat data baru
rumah_baru = np.array([
    [
        kamar_baru,
        luas_tanah_baru,
        luas_rumah_baru,
        jarak_baru
    ]
])


# Normalisasi data baru
rumah_baru_norm = (
    rumah_baru - X_min
) / (
    X_max - X_min
)


# Prediksi
prediksi_norm = (
    np.dot(rumah_baru_norm, W) + b
)


# Denormalisasi
prediksi_harga = (
    prediksi_norm * (Y_max - Y_min)
) + Y_min


print("\n============================================")
print("HASIL ESTIMASI")
print("============================================")

print(
    f"Estimasi harga rumah: "
    f"Rp {prediksi_harga[0][0]:.2f} juta"
)

print(
    f"atau sekitar: "
    f"Rp {prediksi_harga[0][0] * 1_000_000:,.0f}"
)

print("============================================")