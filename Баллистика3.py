import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import pandas as pd

Rz = 6_371.1e3  # Радиус Земли, м
g0 = 9.81  # Ускорение свободного падения на земле, м/с2
rho0 = 1.2754  # Плотность воздуха на земле, кг/м3


deg = np.pi / 180

G_01 = 75_000  # Стартовая масса, кг
P_уд_п1 = 325  # Удельный импульс тяги в пустоте 1 ступени, с
P_уд_п2 = 345  # Удельный импульс тяги в пустоте 2 ступени, с
mu_сум = 0.08  # Суммарный относительный конечный вес
nu_01 = 0.65  # Начальное отношение веса к тяге 1 ступени
P_м1 = 110_000  # Нагрузка на мидель ракеты, кг/м2
nu_п2 = 0.75
lambda_1 = 1.4  # Отношение конечных весов ступеней
lambda_2 = 1.25  # Отношение удельных тяг в пустоте и на земле для 1 ступени
lambda_3 = 0.275  # Отношение начальных весов ступеней
P_м1 = 8_505  # Нагрузка на мидель ракеты, кг/м2

L = 8_000e3  # Ожидаемая дальность, м

# Тяга 1 ступени, кг
P_01 = G_01 * 1/nu_01

# Стартовый вес второй ступени, кг
G_02 = G_01 * lambda_3

# Тяга в пустоте 2 ступени, кг
P_п2 = G_02 / nu_п2

# Площадь миделя ракеты
S_м = G_01 / P_м1

# Относительный конечный вес 1 и 2 ступени
mu_к1 = np.sqrt(lambda_1 * mu_сум)
mu_к2 = mu_к1 / lambda_1

# Конечная масса ступеней, кг
G_к1 = G_01 * mu_к1
G_к2 = G_02 * mu_к2

# Масса конструкции 1 ступени, кг
G_отбр = G_к1 - G_02

# Масса топлива, кг
G_т1 = G_01 - G_к1
G_т2 = G_02 - G_к2

# Удельный импульс тяги на земле 1 ступени, с
P_уд_01 = P_уд_п1 / lambda_2

# Массовый расход, кг/с
G_р_1 = P_01 / P_уд_01
G_р_2 = P_п2 / P_уд_п2

# Тяга 1 ступени в пустоте
P_п1 = P_уд_п1 * G_р_1

# Разница между тягой в пустоте и тягой на земле 1 ступени
Sa_p0 = P_п1 - P_01

# Время работы двигателя, c
t_к1 = G_т1 / G_р_1
t_к2 = G_т2 / G_р_2

# Время полета 1 ступени
dt = 1
t1 = np.arange(0, t_к1 + dt, dt)
t2 = np.arange(0, t_к2 + dt, dt)

h_к = 300e3  # Приближенная высота активного участка, м
l_к = 600e3  # Приближенная дальность активного участка, м

# Оптимальный угол наклона касательной к траектории относительного местного горизонта, рад
beta_с = (L - l_к) / Rz
r_к = Rz + h_к
theta_м_опт = 0.5 * \
    np.arctan((Rz * np.sin(beta_с)) / (r_к - Rz * np.cos(beta_с)))

# Угол в конце активного участка 1 ступени
theta_м1 = theta_м_опт + 10 * deg

# Угол наклона тангажа в конце активного участка 1 ступени
var_theta_к1 = theta_м1


def var_theta_func(var_theta_н1, var_theta_к1, th, t):
    t_end = t[-1]

    var_theta = np.zeros_like(t)
    for i in range(len(t)):
        if 0 <= t[i] <= th:
            var_theta[i] = var_theta_н1
        else:
            var_theta[i] = (var_theta_н1 - var_theta_к1) / \
                (t_end - th)**2 * (t_end - t[i])**2 + var_theta_к1

    return var_theta


def Get_atmosphere_data(path):
    atm_data = pd.read_csv(path)
    idx_p0 = np.abs(atm_data["h_m"]).argmin()
    p0 = atm_data["P_Pa"][idx_p0]

    return atm_data, p0


atm_data, p0 = Get_atmosphere_data("gost4401_81_geometric_height.csv")


def calculate_atm(h):

    idx_h = np.abs(atm_data["h_m"] - h).argmin()
    # h = atm_data["h_m"][idx_h]
    p = atm_data["P_Pa"][idx_h]
    rho = atm_data["rho_kg_m3"][idx_h]
    a = atm_data["a_m_s"][idx_h]

    return p, rho, a


def calculate_Cx(M, h):
    if 0 <= M < 0.8:
        Cx = 0.29
    elif 0.9 < M <= 1.068:
        Cx = M - 0.51
    else:
        Cx = 0.081 + 0.5 * M**(-1)

    return Cx


def calculate_Cy_alpha(M):
    if 0 <= M < 0.25:
        Cy_alpha = 2.8
    elif 0.25 <= M < 1.1:
        Cy_alpha = 2.9 + 0.447 * (M - 0.25)
    elif 1.1 <= M < 1.6:
        Cy_alpha = 3.18 - 0.66 * (M - 1.1)
    elif 1.6 <= M < 3.55:
        Cy_alpha = 2.85 + 0.35 * (M - 1.6)
    else:
        Cy_alpha = 3.55
    return Cy_alpha


# Время вертикального полета, с
th = 4

var_theta_len = var_theta_func(90*deg, var_theta_к1, th, t1)


def var_theta_t(time, t):
    idx_t = np.abs(t - time).argmin()
    return var_theta_len[idx_t]


def derivatives(time, vec):

    V = vec[0]
    y = vec[1]
    x = vec[2]
    theta = vec[3]

    # Текущая масса ракеты
    m = G_01 - G_р_1 * time

    # Угол тангажа
    var_theta = var_theta_t(time, t1)
    # print(var_theta/deg)

    # Центральный угол
    beta = np.arctan(x/(Rz + y))

    # Угол наклона вектора скорости к местному горизонту
    # theta = var_theta
    theta_м = beta + theta

    # Угол атаки
    alpha = var_theta - theta

    # Высота ракеты над поверхностью земли
    h = np.sqrt(x**2 + (Rz + y)**2) - Rz

    # Давление, плотность и скорость звука на высоте
    p, rho, a = calculate_atm(h)

    # TODO Тяга в Н
    P = P_п1 * g0 - Sa_p0 * p/p0 * g0

    # ускорение свободного падения
    g = g0 * (Rz / (Rz + h))**2

    # Скоростной напор
    q = 0.5 * rho * V**2

    # Число Маха
    M = V/a

    # Коэффициент лобового сопротивления
    Cx = calculate_Cx(M, h)
    Cy_alpha = calculate_Cy_alpha(M)
    # Лобовое сопротивление
    X = Cx * q * S_м
    Y = Cy_alpha * q * S_м * alpha

    dV_dt = (P * np.cos(alpha) - X) / m - g * np.sin(theta_м)
    dy_dt = V * np.sin(theta)
    dx_dt = V * np.cos(theta)
    if V == 0:
        dtheta_dt = 0
    else:
        dtheta_dt = 1 / (m * V) * (P * np.sin(alpha) + Y) - \
            g/V * np.cos(theta_м)

    return np.array([dV_dt, dy_dt, dx_dt, dtheta_dt])


def rk4_system(func, y0, t, h):
    """
    Для систем дифференциальных уравнений
    """

    # Преобразуем в массив
    y0 = np.asarray(y0, dtype=float)

    n_vars = len(y0)
    y = np.zeros((len(t), n_vars))
    y[0] = y0

    for i in range(len(t)-1):
        ti = t[i]
        yi = y[i]

        k1 = func(ti, yi)
        k2 = func(ti + h/2, yi + h * k1 / 2)
        k3 = func(ti + h/2, yi + h * k2 / 2)
        k4 = func(ti + h, yi + h * k3)

        y[i+1] = yi + h * (k1 + 2*k2 + 2*k3 + k4) / 6

    return t, y


def separation(sep_time):

    pass


y0 = np.array([0, 0, 0, var_theta_len[0]])


t1, y = rk4_system(derivatives, y0, t1, dt)

t = t1
V = y[:, 0]
Y = y[:, 1]
X = y[:, 2]
theta = y[:, 3]

h = np.sqrt(X**2 + (Rz + Y)**2) - Rz
htot = h/1000_000 + Rz/1000_000
# Давление, плотность и скорость звука на высоте
p = np.zeros_like(t, dtype=np.float32)
rho = np.zeros_like(t, dtype=np.float32)
a = np.zeros_like(t, dtype=np.float32)

for i in range(len(t)):
    p[i], rho[i], a[i] = calculate_atm(h[i])

# Центральный угол
beta = np.arctan(X/(Rz + Y))

# Угол атаки
alpha = var_theta_len - theta

# Дальность полета 1 ступени
l_к1 = Rz * beta[-1]

# Тяга
P = P_п1 - Sa_p0 * p/p0

# Число Маха
M = V/a

# Текущая масса ракеты
m = G_01 - G_р_1 * t


Rz_plot = np.zeros_like(t) + Rz/1000_000
theta_plot = np.linspace(0, 2*np.pi, t.shape[0])

fig = plt.figure(figsize=(10, 8))
ax1 = fig.add_subplot(3, 2, 1)
ax1.grid(True, linestyle=":")
ax1.plot(t, h/1000)
ax1.set(xlabel="t, с", ylabel="Высота h, км")

ax2 = fig.add_subplot(3, 2, 2, projection='polar')
ax2.plot(theta_plot, Rz_plot)
ax2.plot(beta, htot)
ax2.set(xlabel="theta")

ax3 = fig.add_subplot(3, 2, 3)
ax3.grid(True, linestyle=":")
twin1 = ax3.twinx()

p1, = ax3.plot(t, V/1000, label="Скорость, км/с")
p2, = twin1.plot(t, M, label="Число Маха", color="orange")

ax3.set(xlabel="t, с", ylabel="Относительная скорость, км/с")
twin1.set(ylabel="Число маха")

ax3.yaxis.label.set_color(p1.get_color())
twin1.yaxis.label.set_color(p2.get_color())

ax3.tick_params(axis='y', colors=p1.get_color())
twin1.tick_params(axis='y', colors=p2.get_color())

ax3.legend(handles=[p1, p2])

ax4 = fig.add_subplot(3, 2, 4)
ax4.grid(True, linestyle=":")
ax4.plot(t, P/1000)
ax4.set(xlabel="t, с", ylabel="Тяга, т")

ax5 = fig.add_subplot(3, 2, 5)
ax5.grid(True, linestyle=":")
ax5.grid(True, linestyle=":")
ax5.plot(t, var_theta_len/deg, label="Тангаж")
ax5.plot(t, beta/deg, label="Центральный угол")
ax5.plot(t, alpha/deg, label="Угол атаки")
ax5.set(xlabel="t, с", ylabel="Углы, град")
ax5.legend()

ax6 = fig.add_subplot(3, 2, 6)
ax6.grid(True, linestyle=":")
ax6.plot(X/1000, Y/1000)
ax6.set(xlabel="Дальность полета X, км", ylabel="Высота полета Y, км")

plt.tight_layout(pad=3.0)
plt.show()


def stats():
    print(f"Стартовая масса 1 ступени: {G_01:.0f} кг")
    print(f"Стартовая масса 2 ступени: {G_02:.0f} кг")
    print(f"Тяга 1 ступени на земле: {P_01:.0f} кг")
    print(f"Тяга 1 ступени в пустоте: {P_п1:.0f} кг")
    print(f"Тяга 2 ступени в пустоте: {P_п2:.0f} кг")
    print(f"Расход 1 ступени: {G_р_1:.2f} кг/c")
    print(f"Расход 2 ступени: {G_р_2:.2f} кг/c")
    print(f"Относительный конечный вес 1 ступени: {mu_к1:.4f}")
    print(f"Относительный конечный вес 2 ступени: {mu_к2:.4f}")
    print(f"Конечная масса 1 ступени: {G_к1:.0f} кг")
    print(f"Конечная масса 2 ступени: {G_к2:.0f} кг")
    print(
        f"Разница между тягой в пустоте и тягой на земле 1 ступени: {Sa_p0:.0f} кг")
    print(f"Площадь миделя 1 ступени: {S_м:.3f} м2")
    print(f"Время работы двигателей: {t_к1:.2f} с, {t_к2:.2f} с")
    print(
        f"Оптимальный угол наклона траектории относительно местного горизонта: {theta_м_опт/deg:.2f} град")
    print(
        f"Угол наклона траектории относительно местного горизонта в конце 1 ступени: {theta_м1/deg:.2f} град")

    print(f"Высота полета 1 ступени: {h[-1]/1000:.2f} км")
    print(
        f"Скорость в конце активного участка 1 ступени: {V[-1]/1000:.2f} км/c")
    print(f"Дальность полета 1 ступени X: {X[-1]/1000:.2f} км")
    print(
        f"Фактическая дальность полета 1 ступени по дуге: {l_к1/1000:.2f} км")


stats()
