import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

Rz = 6371e3
g0 = 9.81
rho0 = 1.2754
hscale = 10.4e3

deg = np.pi / 180

CD = 0.3

diam = 3.05  # м, Диаметр ракеты
Sm = np.pi / 4 * diam**2  # м2, Площадь миделя
Mт = 111_130  # кг, масса топлива
Mпн = 32_000  # кг, масса ПН
Mконст = 6_736  # кг, масса конструкции
m0 = Mт + Mпн + Mконст

t_burn = 356
m_dot = Mт / t_burn
P_0 = 1_900_000  # Н, тяга
h_turn = 1000  # м, высота начала разворота

t_max = 1400
v0 = 0
psi0 = 0. * deg
theta0 = 0
h0 = 0


def derivatives(t, y):
    v = y[0]
    psi = y[1]
    theta = y[2]
    h = y[3]

    g = g0/(1+h/Rz)**2
    rho = rho0 * np.exp(-h/hscale)
    D = 1/2 * rho * v**2 * Sm * CD * 0

    if t < t_burn:
        m = m0 - m_dot*t
        P = P_0
    else:
        m = m0 - m_dot*t_burn
        P = 0

    if h <= h_turn:
        psi_dot = 0
        v_dot = P/m - D/m - g
        theta_dot = 0
        h_dot = v
    else:
        phi_dot = g * np.sin(psi) / v
        v_dot = P / m - D/m - g*np.cos(psi)
        h_dot = v * np.cos(psi)
        theta_dot = v * np.sin(psi) / (Rz + h)
        psi_dot = phi_dot - theta_dot
    return np.array([v_dot, psi_dot, theta_dot, h_dot])


""" sol = solve_ivp(derivatives, [0, t_max],
                [v0, psi0, theta0, h0], max_step=0.5, method='RK45', rtol=1e-8,
                atol=1e-10) """


def rk4_system(func, t_span, y0, h):
    """
    Для систем дифференциальных уравнений
    """
    t0, t_end = t_span
    t = np.arange(t0, t_end + h, h)

    # Преобразуем в массив
    y0 = np.asarray(y0, dtype=float)

    n_vars = len(y0)
    y = np.zeros((len(t), n_vars))
    y[0] = y0

    for i in range(len(t) - 1):
        ti = t[i]
        yi = y[i]

        k1 = func(ti, yi)
        k2 = func(ti + h/2, yi + h * k1 / 2)
        k3 = func(ti + h/2, yi + h * k2 / 2)
        k4 = func(ti + h, yi + h * k3)

        y[i+1] = yi + h * (k1 + 2*k2 + 2*k3 + k4) / 6

    return t, y


y0 = np.array([v0, psi0, theta0, h0])


t, y = rk4_system(derivatives, [0, t_max], y0, 0.5)

vrel = np.abs(y[:, 0]/1000)
# vabs = vrel + Rz * omega/1000
psi = y[:, 1]
psi_deg = psi / deg
theta = y[:, 2]
dr = theta*Rz/1000
h = y[:, 3]/1000
htot = h + Rz/1000


""" vrel = np.abs(sol.y[0]/1000)
# vabs = vrel + Rz * omega/1000
psi = sol.y[1]
psi_deg = psi / deg
theta = sol.y[2]
dr = theta*Rz/1000
h = sol.y[3]/1000
htot = h + Rz/1000
t = sol.t """

# print(dr[0:1000]/deg)

Rz_plot = np.zeros_like(t) + Rz/1000
theta_plot = np.linspace(0, 2*np.pi, t.shape[0])


fig = plt.figure(figsize=(10, 8))
ax1 = fig.add_subplot(3, 2, 1)
ax1.plot(t, h)
ax1.set(xlabel="t, с", ylabel="Высота h, км")

ax2 = fig.add_subplot(3, 2, 2, projection='polar')
ax2.plot(theta, htot)
ax2.plot(theta_plot, Rz_plot)
ax2.set(xlabel="theta")

ax3 = fig.add_subplot(3, 2, 3)
ax3.plot(t, vrel)
ax3.set(xlabel="t, с", ylabel="Относительная скорость, км/с")

ax4 = fig.add_subplot(3, 2, 4)
ax4.plot(t, dr)
ax4.set(xlabel="t, с", ylabel="Дальность полета, км")

ax5 = fig.add_subplot(3, 2, 5)
ax5.plot(t, psi_deg)
ax5.set(xlabel="t, с", ylabel="Угол между вектором скорости и местной вертикалью")

ax6 = fig.add_subplot(3, 2, 6)
ax6.plot(dr, h)
ax6.set(xlabel="Дальность полета, км", ylabel="Высота полета, км")

plt.tight_layout(pad=3.0)
plt.show()
