import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from scipy import interpolate

Rz = 6371e3
g0 = 9.81
rho0 = 1.2754
hscale = 10.4e3

deg = np.pi / 180

CD = 0.3

diam = 2  # м, Диаметр ракеты
m0 = 38_082+13323+2400
Sm = np.pi / 4 * diam**2  # м2, Площадь миделя
Mт = 34_640  # кг, масса топлива
Mпн = 13_323+2400  # кг, масса ПН
Mконст = m0-Mт - Mпн  # кг, масса конструкции


t_burn = 95
m_dot = Mт / t_burn

P_0 = 3257*360.91  # Н, тяга
h_turn = 1000  # м, высота начала разварота

t_max = 1400
u0 = 0
w0 = 0
x0 = 0
y0 = 0
gamma0 = 0
psi0 = 0 * deg
# theta0 = (90-0.3) * deg
theta0 = 90 * deg - gamma0 - psi0
alpha = -0. * deg

dt = 0.1

history = {
    'theta': [],
    'gamma': [],
    'S_y': [],
    'v': [],
    'u': [],
    'w': []
}


def calculate_theta(u, w, prev_theta=None):
    """
    Улучшенное вычисление угла с защитой от разрывов
    """
    v = np.sqrt(u**2 + w**2)

    if v < 1e-6:  # Очень маленькая скорость
        return theta0 if prev_theta is None else prev_theta

    # Используем arctan2 для правильного определения квадранта
    theta = np.arctan2(w, u)
    # theta = np.arcsin(np.sqrt(v**2-u**2)/v)

    # Убираем разрывы при переходе через 2π
    """ if prev_theta is not None:
        # Нормализуем разность углов
        diff = theta - prev_theta
        diff = (diff + np.pi) % (2 * np.pi) - np.pi
        theta = prev_theta + diff """

    return theta


def derivatives(t, y):

    u = y[0]
    w = y[1]
    x = y[2]
    y_h = y[3]

    """ psi = y[4]
    gamma = y[5] """

    v = np.sqrt(u**2 + w**2)
    if u < 0:
        v *= -1
    if w < 0:
        v *= -1
    r = np.sqrt((Rz+y_h)**2 + x**2)
    h = r - Rz
    gamma = np.arcsin(x/r) if np.arcsin(x/r) > 1e-10 else 0

    g = g0/(1+h/Rz)**2
    rho = rho0 * np.exp(-h/hscale)
    D = 1/2 * rho * np.abs(v) * v * Sm * CD * 0

    if t < t_burn:
        m = m0 - m_dot*t
        P = P_0
    else:
        m = m0 - m_dot*t_burn
        P = 0

    prev_theta = history['theta'][-1][1] if history['theta'] else theta0
    prev_u = history['u'][-1][1] if history['u'] else u0
    prev_w = history['w'][-1][1] if history['w'] else w0
    theta = calculate_theta(u, w, prev_theta)

    # theta = 90*deg - gamma - psi
    delta = 3 * deg

    P_1_x = P * np.sin(delta) * 0
    P_1_y = P * np.cos(delta) * 0

    S_y = D * np.sin(theta)

    if h <= h_turn:
        """ psi_dot = 0
        gamma_dot = 0

        u_dot = 0 """

        u_dot = (P * np.cos(theta0-alpha) - D * np.cos(theta0-alpha)) / \
            m - g * np.sin(gamma0)
        w_dot = (P * np.sin(theta0-alpha) - D * np.sin(theta0-alpha)) / \
            m - g * np.cos(gamma0)

    else:
        """ phi_dot = g * np.sin(psi) / v
        gamma_dot = v * np.sin(psi) / (Rz + h)
        psi_dot = phi_dot - gamma_dot """

        u_dot = (P * np.cos(theta-alpha) - D *
                 np.cos(theta-alpha)) / m - g * np.sin(gamma)
        w_dot = (P * np.sin(theta-alpha) - D *
                 np.sin(theta-alpha)) / m - g * np.cos(gamma)

    u = u + u_dot*dt
    w = w + w_dot*dt

    # Сохраняем историю
    history['theta'].append([t, theta])
    history['gamma'].append([t, gamma])
    history['S_y'].append([t, S_y])
    history['v'].append([t, v])
    history['u'].append([t, u])
    history['w'].append([t, w])

    if t < 0:
        m = m0 - m_dot*t
        P = 0
        return [u0, w0, x0, y0]

    return np.array([u_dot, w_dot, u, w])


# t = np.linspace(0, t_max, 10000)
""" sol = solve_ivp(derivatives, [0, t_max],
                [u0, w0, x0, y0], first_step=0.5, min_step=0.5, max_step=0.5, method='RK45', rtol=1e-8,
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


y0 = np.array([u0, w0, x0, y0])


t, y = rk4_system(derivatives, [0, t_max], y0, dt)


u = y[:, 0]/1000
w = y[:, 1]/1000
x = y[:, 2]/1000
y_h = y[:, 3]/1000
""" psi = y[:, 4]
psi_deg = psi / deg
gamma = y[:, 5] """


""" t = sol.t
u = sol.y[0]/1000
w = sol.y[1]/1000
x = sol.y[2]/1000
y = sol.y[3]/1000 """


v = np.sqrt(u**2 + w**2)
htot = np.sqrt((Rz/1000+y_h)**2 + x**2)
h = htot - Rz/1000

print(h[940])
# Интерполяция углов


def process_angle_history(hist_data):
    """Обработка истории углов с защитой от разрывов"""
    times = np.array(hist_data)[:, 0]
    angles = np.array(hist_data)[:, 1]
    # print(times)
    # Убираем разрывы в угле
    angles_unwrapped = np.unwrap(angles)

    # Интерполируем
    interpolator = interpolate.interp1d(
        times, angles_unwrapped, kind='linear', bounds_error=False, fill_value='extrapolate')

    return interpolator(t)


# print(w[:100])
# print(u[:100])

# Получаем сглаженные углы
theta = process_angle_history(history['theta'])
gamma = process_angle_history(history['gamma'])


theta_deg = theta / deg
gamma_deg = gamma / deg

i = 1
# print(np.atan2(u[i], w[i])/deg)

dr = gamma*Rz/1000


Rz_plot = np.zeros_like(t) + Rz/1000
theta_plot = np.linspace(0, 2*np.pi, t.shape[0])


fig = plt.figure(figsize=(10, 8))
ax1 = fig.add_subplot(3, 2, 1)
ax1.plot(t, h)
ax1.set(xlabel="t, с", ylabel="Высота h, км")

ax2 = fig.add_subplot(3, 2, 2, projection='polar')
ax2.plot(gamma, htot)
ax2.plot(theta_plot, Rz_plot)
ax2.set(xlabel="gamma")

ax3 = fig.add_subplot(3, 2, 3)
ax3.plot(t, v)
ax3.set(xlabel="t, с", ylabel="Относительная скорость, км/с")

ax4 = fig.add_subplot(3, 2, 4)
ax4.plot(t, dr)
ax4.set(xlabel="t, с", ylabel="Дальность полета, км")

""" ax5 = fig.add_subplot(3, 2, 5)
ax5.plot(t, theta_deg)
ax5.set(xlabel="t, с", ylabel="Угол наклона траектории") """

psi_deg = 90 - gamma_deg - theta_deg
ax5 = fig.add_subplot(3, 2, 5)
ax5.plot(t, psi_deg)
ax5.set(xlabel="t, с", ylabel="Пси")

ax6 = fig.add_subplot(3, 2, 6)
ax6.plot(dr, h)
ax6.set(xlabel="Дальность полета, км", ylabel="Высота полета, км")

plt.tight_layout(pad=3.0)
plt.show()
