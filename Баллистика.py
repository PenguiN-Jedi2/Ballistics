import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from dataclasses import dataclass, field

from AtmosphereModel import AtmosphereModel
from AerodynamicsCalculator import AerodynamicsCalculator
from GravityCalculator import GravityCalculator
from GuidanceSystem import GuidanceSystem

# Константы
Rz = 6_371.1e3  # Радиус Земли, м
g0 = 9.81  # Ускорение свободного падения на земле, м/с2
rho0 = 1.2754  # Плотность воздуха на земле, кг/м3

deg = np.pi / 180


@dataclass
class StageParameters:
    """Параметры одной ступени"""
    initial_mass: float  # Стартовая масса, кг
    impulse_vacuum: float  # Удельный импульс тяги в пустоте, с


@dataclass
class TrajectoryParameters:
    """Параметры траектории"""
    initial_altitude: float  # Начальная высота, м
    initial_velocity: float  # Начальная скорость, м/с
    initial_pitch_angle: float  # Начальный угол тангажа, рад
    target_range: float  # Целевая дальность, м
    coast_altitude: float = 300e3  # Приближенная высота активного участка, м
    coast_range: float = 600e3  # Приближенная дальность активного участка, м


class rocket():
    def __init__(self,
                 init_cond: dict,
                 atmosphere: AtmosphereModel,
                 aerodynamics: AerodynamicsCalculator,
                 gravity: GravityCalculator
                 ) -> None:

        self.atmosphere = atmosphere
        self.aerodynamics = aerodynamics
        self.gravity = gravity

        self.G_01 = 75_000  # Стартовая масса, кг
        self.P_уд_п1 = 325  # Удельный импульс тяги в пустоте 1 ступени, с
        self.P_уд_п2 = 345  # Удельный импульс тяги в пустоте 2 ступени, с
        self.mu_сум = 0.08  # Суммарный относительный конечный вес
        self.nu_01 = 0.65  # Начальное отношение веса к тяге 1 ступени
        self.P_м1 = 110_000  # Нагрузка на мидель ракеты, кг/м2
        self.nu_п2 = 0.75
        self.lambda_1 = 1.4  # Отношение конечных весов ступеней
        self.lambda_2 = 1.25  # Отношение удельных тяг в пустоте и на земле для 1 ступени
        self.lambda_3 = 0.275  # Отношение начальных весов ступеней
        self.P_м1 = 8_505  # Нагрузка на мидель ракеты, кг/м2

        self.L = 8_000e3  # Ожидаемая дальность, м

        self.h_к = 300e3  # Приближенная высота активного участка, м
        self.l_к = 600e3  # Приближенная дальность активного участка, м

        self.var_theta_н1 = init_cond["var_theta0"]  # Начальный угол тангажа

        self.dt = 1

        self.th = 4

        self.y0 = np.array([
            init_cond["V0"],
            init_cond["Y0"],
            init_cond["X0"],
            init_cond["var_theta0"]
        ])

        # Выполнение предварительных вычислений
        self.pre_calc()
        self.guidanceSystem = GuidanceSystem(
            time=[self.t1, self.t2],
            initial_pitch=90*deg,
            final_pitch=[self.var_theta_к1, self.theta_м_опт],
            vertical_time=self.th
        )

        self.var_theta_1 = self.guidanceSystem.stage_pitch_angle["stage_1"]
        self.var_theta_2 = self.guidanceSystem.stage_pitch_angle["stage_2"]

    def pre_calc(self):
        # Тяга 1 ступени, кг
        self.P_01 = self.G_01 * 1/self.nu_01

        # Стартовый вес второй ступени, кг
        self.G_02 = self.G_01 * self.lambda_3

        # Тяга в пустоте 2 ступени, кг
        self.P_п2 = self.G_02 / self.nu_п2

        # Площадь миделя ракеты
        self.S_м = self.G_01 / self.P_м1

        # Относительный конечный вес 1 и 2 ступени
        self.mu_к1 = np.sqrt(self.lambda_1 * self.mu_сум)
        self.mu_к2 = self.mu_к1 / self.lambda_1

        # Конечная масса ступеней, кг
        self.G_к1 = self.G_01 * self.mu_к1
        self.G_к2 = self.G_02 * self.mu_к2

        # Масса конструкции 1 ступени, кг
        self.G_отбр = self.G_к1 - self.G_02

        # Масса топлива, кг
        self.G_т1 = self.G_01 - self.G_к1
        self.G_т2 = self.G_02 - self.G_к2

        # Удельный импульс тяги на земле 1 ступени, с
        self.P_уд_01 = self.P_уд_п1 / self.lambda_2

        # Массовый расход, кг/с
        self.G_р_1 = self.P_01 / self.P_уд_01
        self.G_р_2 = self.P_п2 / self.P_уд_п2

        # Тяга 1 ступени в пустоте
        self.P_п1 = self.P_уд_п1 * self.G_р_1

        # Разница между тягой в пустоте и тягой на земле 1 ступени
        self.Sa_p0 = self.P_п1 - self.P_01

        # Время работы двигателя, c
        self.t_к1 = self.G_т1 / self.G_р_1
        self.t_к2 = self.G_т2 / self.G_р_2

        # Время полета 1 ступени

        self.t1 = np.arange(0, self.t_к1 + self.dt, self.dt)
        self.t2 = np.arange(0, self.t_к2 + self.dt, self.dt)

        # Оптимальный угол наклона касательной к траектории относительного местного горизонта, рад
        self.beta_с = (self.L - self.l_к) / Rz
        self.r_к = Rz + self.h_к
        self.theta_м_опт = 0.5 * \
            np.arctan((Rz * np.sin(self.beta_с)) /
                      (self.r_к - Rz * np.cos(self.beta_с)))

        # Угол в конце активного участка 1 ступени
        self.theta_м1 = self.theta_м_опт + 10 * deg

        # Угол наклона тангажа в конце активного участка 1 ступени
        self.var_theta_к1 = self.theta_м1

        self.atm_data, self.p0 = self.Get_atmosphere_data(
            "gost4401_81_geometric_height.csv")

    def Get_atmosphere_data(self, path):
        atm_data = pd.read_csv(path)
        idx_p0 = np.abs(atm_data["h_m"]).argmin()
        p0 = atm_data["P_Pa"][idx_p0]

        return atm_data, p0

    def calculate_atm(self, h):

        idx_h = np.abs(self.atm_data["h_m"] - h).argmin()
        # h = atm_data["h_m"][idx_h]
        p = self.atm_data["P_Pa"][idx_h]
        rho = self.atm_data["rho_kg_m3"][idx_h]
        a = self.atm_data["a_m_s"][idx_h]

        return p, rho, a

    def calculate_Cx(self, M):
        if 0 <= M < 0.8:
            Cx = 0.29
        elif 0.9 < M <= 1.068:
            Cx = M - 0.51
        else:
            Cx = 0.081 + 0.5 * M**(-1)

        return Cx

    def calculate_Cy_alpha(self, M):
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

    def var_theta_t(self, var_theta, time, t):
        idx_t = np.abs(t - time).argmin()

        return var_theta[idx_t]

    def derivatives(self, time, vec):

        V = vec[0]
        y = vec[1]
        x = vec[2]
        theta = vec[3]

        # Текущая масса ракеты
        m = self.G_01 - self.G_р_1 * time

        # Угол тангажа
        var_theta = self.guidanceSystem.get_properties(time)['pitch_angle']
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
        atm = self.atmosphere.get_properties(h)

        # TODO Тяга в Н
        P = self.P_п1 * g0 - self.Sa_p0 * atm['pressure']/self.p0 * g0

        # ускорение свободного падения
        g = g0 * (Rz / (Rz + h))**2

        forces = self.aerodynamics.calculate_forces(
            velocity=V,
            altitude=h,
            mid_area=self.S_м,
            angle_of_attack=alpha,
            atmosphere=self.atmosphere
        )

        dV_dt = (P * np.cos(alpha) - forces['drag']) / m - g * np.sin(theta_м)
        dy_dt = V * np.sin(theta)
        dx_dt = V * np.cos(theta)
        if V == 0:
            dtheta_dt = 0
        else:
            dtheta_dt = 1 / (m * V) * (P * np.sin(alpha) + forces["lift"]) - \
                g/V * np.cos(theta_м)

        return np.array([dV_dt, dy_dt, dx_dt, dtheta_dt])

    def derivatives_2(self, time, vec):

        V = vec[0]
        y = vec[1]
        x = vec[2]
        theta = vec[3]

        # Текущая масса ракеты
        m = self.G_02 - self.G_р_2 * time

        # Угол тангажа
        var_theta = self.guidanceSystem.get_properties(
            time+self.t_к2)['pitch_angle']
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
        p, rho, a = self.calculate_atm(h)

        # TODO Тяга в Н
        P = self.P_п2 * g0

        # ускорение свободного падения
        g = g0 * (Rz / (Rz + h))**2

        # Скоростной напор
        q = 0.5 * rho * V**2

        # Число Маха
        M = V/a

        # Коэффициент лобового сопротивления
        Cx = self.calculate_Cx(M)
        Cy_alpha = self.calculate_Cy_alpha(M)
        # Лобовое сопротивление
        X = Cx * q * self.S_м
        Y = Cy_alpha * q * self.S_м * alpha

        dV_dt = (P * np.cos(alpha) - X) / m - g * np.sin(theta_м)
        dy_dt = V * np.sin(theta)
        dx_dt = V * np.cos(theta)
        if V == 0:
            dtheta_dt = 0
        else:
            dtheta_dt = 1 / (m * V) * (P * np.sin(alpha) + Y) - \
                g/V * np.cos(theta_м)

        return np.array([dV_dt, dy_dt, dx_dt, dtheta_dt])

    def rk4_system(self, func, y0, t, h):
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

    def solve(self, y0):

        t1, y = self.rk4_system(self.derivatives, y0, self.t1, self.dt)

        V1 = y[:, 0]
        Y1 = y[:, 1]
        X1 = y[:, 2]
        theta1 = y[:, 3]

        y02 = np.array([V1[-1], Y1[-1], X1[-1], self.var_theta_2[0]])

        t2, y2 = self.rk4_system(self.derivatives_2, y02, self.t2, self.dt)

        V2 = y2[:, 0]
        Y2 = y2[:, 1]
        X2 = y2[:, 2]
        theta2 = y2[:, 3]

        return t1, V1, Y1, X1, theta1, t2, V2, Y2, X2, theta2

    def get_result(self):

        y0 = self.y0
        t1, V1, Y1, X1, theta1, t2, V2, Y2, X2, theta2 = self.solve(y0)

        t = np.concatenate((t1, t2+t1[-1]))
        V = np.concatenate((V1, V2))
        Y = np.concatenate((Y1, Y2))
        X = np.concatenate((X1, X2))
        theta = np.concatenate((theta1, theta2))
        var_theta = np.concatenate((self.var_theta_1, self.var_theta_2))

        h = np.sqrt(X**2 + (Rz + Y)**2) - Rz
        htot = h/1000_000 + Rz/1000_000
        # Давление, плотность и скорость звука на высоте
        p = np.zeros_like(t, dtype=np.float32)
        rho = np.zeros_like(t, dtype=np.float32)
        a = np.zeros_like(t, dtype=np.float32)

        for i in range(len(t)):
            p[i], rho[i], a[i] = self.calculate_atm(h[i])

        # Центральный угол
        beta = np.arctan(X/(Rz + Y))

        # Угол атаки
        alpha = var_theta - theta

        # Дальность полета ракеты
        l_к = Rz * beta[-1]

        # Тяга
        P1 = R1.P_п1 - R1.Sa_p0 * p[:t1.shape[0]]/R1.p0
        P2 = R1.P_п2 * np.ones_like(t2)

        P = np.concatenate((P1, P2))

        # Число Маха
        M = V/a

        # Текущая масса ракеты
        m1 = self.G_01 - self.G_р_1 * t1
        m2 = self.G_02 - self.G_р_2 * t2
        m = np.concatenate((m1, m2))

        return [t, V, Y, X, theta, h, htot, p, rho, a, beta, alpha, l_к, P, M, m, var_theta, self.G_01, self.G_02, self.P_01, self.P_п1, self.P_п2, self.G_р_1, self.G_р_2, self.mu_к1, self.mu_к2, self.G_к1, self.G_к2, self.Sa_p0, self.S_м, self.t_к1, self.t_к2, self.theta_м_опт, self.theta_м1]

    def print_plots(self, results):
        t, V, Y, X, theta, h, htot, p, rho, a, beta, alpha, l_к, P, M, m, var_theta, G_01, G_02, P_01, P_п1, P_п2, G_р_1, G_р_2, mu_к1, mu_к2, G_к1, G_к2, Sa_p0, S_м, t_к1, t_к2, theta_м_опт, theta_м1 = results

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
        ax5.plot(t, var_theta/deg, label="Тангаж")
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

    def print_stats(self, results):
        t, V, Y, X, theta, h, htot, p, rho, a, beta, alpha, l_к, P, M, m, var_theta, G_01, G_02, P_01, P_п1, P_п2, G_р_1, G_р_2, mu_к1, mu_к2, G_к1, G_к2, Sa_p0, S_м, t_к1, t_к2, theta_м_опт, theta_м1 = results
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

        print(
            f"Скорость в конце АУТ: {V[-1]/1000:.2f} км/c")
        print(f"Дальность полета АУТ (Х): {X[-1]/1000:.2f} км")
        print(
            f"Фактическая дальность АУТ по дуге: {l_к/1000:.2f} км")
        print(
            f"Фактическая высота АУТ: {h[-1]/1000:.2f} км")
        print(
            f"Угол атаки в конце АУТ: {alpha[-1]/deg:.2f} град")
        print(
            f"Угол тангажа в конце АУТ: {var_theta[-1]/deg:.2f} град")

        atm = self.atmosphere.get_properties(1001)
        print(atm)


Init_cond = {
    "V0": 0,
    "Y0": 0,
    "X0": 0,
    "var_theta0": 90*deg
}

R1 = rocket(Init_cond,
            atmosphere=AtmosphereModel("gost4401_81_geometric_height.csv"),
            aerodynamics=AerodynamicsCalculator(),
            gravity=GravityCalculator())


results = R1.get_result()

R1.print_plots(results)
R1.print_stats(results)
