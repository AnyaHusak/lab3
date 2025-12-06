import numpy as np
import matplotlib.pyplot as plt
import time

# Рекурсивна функція FFT
def fft_recursive(f, N, operation_count):
    if N <= 1:
        return f
    even_part = fft_recursive(f[0::2], N // 2, operation_count)
    odd_part = fft_recursive(f[1::2], N // 2, operation_count)

    combined = np.zeros(N, dtype=complex)
    for k in range(N // 2):
        exp_factor = np.exp(-2j * np.pi * k / N)
        combined[k] = even_part[k] + exp_factor * odd_part[k]
        combined[k + N // 2] = even_part[k] - exp_factor * odd_part[k]

        operation_count['multiplications'] += 1  # множення на експоненту
        operation_count['additions'] += 2  # додавання та віднімання

    return combined


# Функція звичайного ДПФ
def dft(f, N, operation_count):
    Ck = np.zeros(N, dtype=complex)
    for k in range(N):
        for n in range(N):
            Ck[k] += f[n] * np.exp(-2j * np.pi * k * n / N)
            operation_count['multiplications'] += 1
            operation_count['additions'] += 1
    return Ck


# Вихідні дані
amplitudes = [0.625000, 0.301777, 0.125000, 0.051777,
              0.125000, 0.051777, 0.125000, 0.301777]
N = 16
t = np.linspace(0, 1, N)

# Формуємо сигнал s(t)
f = np.zeros(N)
for n, A in enumerate(amplitudes):
    f += A * np.cos(2 * np.pi * n * t / N)

#  Обчислення ДПФ 
operation_count_dft = {'multiplications': 0, 'additions': 0}
start_time_dft = time.time()
Ck_dft = dft(f, N, operation_count_dft)
end_time_dft = time.time()

#  Обчислення ШПФ 
operation_count_fft = {'multiplications': 0, 'additions': 0}
start_time_fft = time.time()
Ck_fft = fft_recursive(f, N, operation_count_fft)
end_time_fft = time.time()

#  Результати 
print("ШПФ (швидке перетворення Фур’є)")
print(f"Розмір N = {N}")
print(f"Час обчислення: {end_time_fft - start_time_fft:.6f} секунд")
print(f"Кількість множень: {operation_count_fft['multiplications']}")
print(f"Кількість додавань: {operation_count_fft['additions']}\n")

print("ДПФ (звичайне дискретне перетворення Фур’є)")
print(f"Час обчислення: {end_time_dft - start_time_dft:.6f} секунд")
print(f"Кількість множень: {operation_count_dft['multiplications']}")
print(f"Кількість додавань: {operation_count_dft['additions']}\n")

# Вивід коефіцієнтів ШПФ
print("Коефіцієнти Ck (результати ШПФ):")
for k, coef in enumerate(Ck_fft):
    print(f"C[{k}] = {coef:.4f}")

#  Спектри 
amplitudes_fft = np.abs(Ck_fft)
phases_fft = np.angle(Ck_fft)

amplitudes_dft = np.abs(Ck_dft)
phases_dft = np.angle(Ck_dft)

plt.figure(figsize=(10, 8))

# Амплітудний спектр (ШПФ)
plt.subplot(3, 1, 1)
plt.stem(range(N), amplitudes_fft, linefmt='b-', markerfmt='bo', basefmt=" ")
plt.axhline(0, color='black', linewidth=1)
plt.title('Амплітудний спектр |Ck| (ШПФ)')
plt.xlabel('k')
plt.ylabel('|Ck|')

# Фазовий спектр (ШПФ)
plt.subplot(3, 1, 2)
plt.stem(range(N), phases_fft, linefmt='r-', markerfmt='ro', basefmt=" ")
plt.axhline(0, color='black', linewidth=1)
plt.title('Фазовий спектр arg(Ck) (ШПФ)')
plt.xlabel('k')
plt.ylabel('arg(Ck)')

# Порівняння з ДПФ (амплітудний спектр)
plt.subplot(3, 1, 3)
plt.stem(range(N), amplitudes_dft, linefmt='g-', markerfmt='go', basefmt=" ")
plt.axhline(0, color='black', linewidth=1)
plt.title('Порівняння з ДПФ')
plt.xlabel('k')
plt.ylabel('|Ck|')
plt.legend()

plt.tight_layout()
plt.show()
