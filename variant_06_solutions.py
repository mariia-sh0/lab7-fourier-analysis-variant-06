import numpy as np
import matplotlib.pyplot as plt
import time

# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7


T=1
N=256
t = np.linspace(0, T, N, endpoint=False)
x_clean = 4.0 * (2.0 * (3.0 * t - np.floor(3.0 * t + 0.5)))

rng = np.random.default_rng(seed=6)
noise = rng.normal(loc = 0.0, scale = 0.15, size = 256)
x = x_clean + noise

np.savez("signal_data.npz", t=t, x=x, x_clean = x_clean)
loaded = np.load("signal_data.npz")
loaded_x = loaded["x"]

if np.allclose(x, loaded_x):
    print(f"Зчитаний сигнал збігається із записаним.")
else:
    print(f"Зчитаний сигнал НЕ збігається із записаним.")

    
def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x

def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""
# TODO: 1. Створити нульовий комплексний масив X_trunc такої ж форми, як X
# TODO: 2. Перенести постійну складову X[0] та симетричні гармоніки [1:M+1] і [-M:]
# TODO: 3. Виконати обернене перетворення і повернути дійсну частину (np.real)
    X_trunc = np.zeros_like(X, dtype = np.complex128)
    X_trunc[0] = X[0]
    X_trunc[1:M+1] = X[1:M+1]
    X_trunc[-M:] = X[-M:]
    N = X.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(+2j * np.pi * k * n / N)
    return np.real((W @ X_trunc)/N)




def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
# TODO: Реалізувати базовий випадок (N <= 1) та рекурсивне розбиття на x[::2] іx[1::2]
    N = x.size
    if N<=1:
        return x.astype(np.complex128)
    else:
        even = fft_recursive(x[::2])
        odd = fft_recursive(x[1::2])
        factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
        return np.concatenate([even + factor, even - factor])

is_same_dft = np.allclose(dft_matrix(x), np.fft.fft(x))
is_same_fft = np.allclose(fft_recursive(x), np.fft.fft(x))

x_1024 = rng.normal(size=1024)

start_dft = time.perf_counter()
dft_matrix(x_1024)
end_dft = time.perf_counter()
time_dft = (end_dft - start_dft)*1000

start_fft = time.perf_counter()
fft_recursive(x_1024)
end_fft = time.perf_counter()
time_fft = (end_fft - start_fft)*1000

speedup = time_dft/time_fft
print(f"DFT збігається з np.fft: {is_same_dft}")
print(f"FFT збігається з np.fft: {is_same_fft}")
print(f"Час DFT (N=1024): {time_dft:.3f} мс | Час FFT (N=1024): {time_fft:.3f} мс")
print(f"Прискорення ШПФ: {speedup:.1f}x")


rmse_max = 0.40
M_opt = None
rmse_values = []
X_fft = fft_recursive(x)

for M in range(1, N//2 + 1):
    x_rec = idft_approx(X_fft, M)
    rmse =np.sqrt(np.mean((x - x_rec) ** 2))
    rmse_values.append(rmse)
    if M_opt is None and rmse <= rmse_max:
        M_opt = M

print(f"Оптимальна кількість гармонік M_opt: {M_opt} (RMSE = {rmse_values[M_opt - 1]:.4f})")

M1=5
M2=20
layout_map = [
    ['signal', 'signal'],      
    ['spectrum', 'rmse'],
    ['spectrum', 'residuals']]
fig, ax = plt.subplot_mosaic(layout_map, figsize=(11,6), layout="constrained")

fig.suptitle("Результати спектрального аналізу сигналу")

ax["signal"].scatter(t, idft_approx(X_fft, M), s=14, color = 'violet', linewidth= 0.01, label="Вхідний сигнал x(t)")
ax["signal"].plot(t, idft_approx(X_fft, M1), color = 'red', linewidth= 1.4, linestyle="--", label =f"M1={M1}" )
ax["signal"].plot(t, idft_approx(X_fft, M2), color = 'blue', linewidth= 1.5, linestyle="-", label =f"M2={M2}" )
ax["signal"].plot(t, idft_approx(X_fft, M_opt), color = 'green', linewidth= 1.8, linestyle="-.", label =f"M_opt={M_opt}")

ax["signal"].set_title("Осцилограма сигналів")
ax["signal"].set_xlabel("Час, c")
ax["signal"].set_ylabel("Амплітуда, B")


half = N // 2
freqs = np.arange(half) / T
amps = (2.0 / N) * np.abs(X_fft[:half])
amps[0] = np.abs(X_fft[0]) / N

ax["spectrum"].bar(freqs, amps, width = 0.8, color = "red")

idx_max = np.argmax(amps)
ax["spectrum"].annotate(
    f"Основна частота:{freqs[idx_max]:.0f} Гц",
    xy=(freqs[idx_max], amps[idx_max]),
    xytext=(freqs[idx_max]+15, amps[idx_max]*0.65), 
    arrowprops=dict(arrowstyle="->", color="green", linewidth=1.5), 
    color="green",
    fontweight="bold")

ax["spectrum"].text(
    0.97, 0.95,
    f"Збіг ДПФ з np.fft: {is_same_dft}\nЗбіг ШПФ з np.fft: {is_same_fft}\nЧас ДПФ (N=1024): {time_dft:.3f} мс\n Час ШПФ (N=1024): {time_fft:.3f} мс\nПрискорення ШПФ: {speedup:.1f}x",
    transform=ax["spectrum"].transAxes,
    ha="right",
    va="top",
    fontsize=9,
    bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

ax["spectrum"].set_title("Амплітудний спектр сигналів")
ax["spectrum"].set_xlabel("Частота, Гц")
ax["spectrum"].set_ylabel("Амплітуда, B")



ax["rmse"].plot((range(1, N // 2 + 1)), rmse_values, color = 'green', linewidth= 1.8, linestyle="-", label= "RMSE(M)")
ax["rmse"].axhline(rmse_max, color = 'red', linewidth= 1.3, linestyle="--", label= "Поріг (0.4 B)")
ax["rmse"].scatter([M_opt], [rmse_values[M_opt - 1]], color="blue", zorder=5)
ax["rmse"].set_yscale('log')

ax["rmse"].set_title("Залежність похибки (rmse) від кількості гармонік")
ax["rmse"].set_xlabel("Кількість гармонік, М")
ax["rmse"].set_ylabel("RMSE, (log)")

ax["rmse"].annotate(f"M_opt = {M_opt}\n(RMSE = {rmse_values[M_opt - 1]:.4f})", 
    xy=(M_opt, rmse_values[M_opt-1]),
    xytext=(M_opt-1, rmse_values[M_opt-1]*0.00001), 
    arrowprops=dict(arrowstyle="->", color="blue", linewidth=1.5), 
    color="blue",
    fontweight="bold", 
    fontsize=9,
    bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))



residuals = x - idft_approx(X_fft, M_opt)
mu, sigma = np.mean(residuals), np.std(residuals)
x_grid = np.linspace(np.min(residuals) - 0.1, np.max(residuals) + 0.1, 150)
pdf = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_grid - mu) / sigma) ** 2)

ax["residuals"].hist(residuals, bins=18, density=True, color="#0284C7", alpha= 0.75,  label = "Залишки е" )
ax["residuals"].plot(x_grid, pdf, color="red", linewidth=2.2, linestyle="-", label=f"Норм. розподіл\n(σ={sigma:.3f})")

ax["residuals"].set_title("Розподіл залишків при М_opt = 54")
ax["residuals"].set_xlabel("Залишок е, В")
ax["residuals"].set_ylabel("Щільність")


ax["signal"].legend()
ax["rmse"].legend()
ax["residuals"].legend()

fig.savefig("fourier_analysis_report.png", dpi=300)
plt.show()



