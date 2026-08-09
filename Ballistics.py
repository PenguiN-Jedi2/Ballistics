import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, Union, Dict, Type

from AtmosphereModel import AtmosphereModel
from AerodynamicsCalculator import AerodynamicsCalculator
from GravityCalculator import GravityCalculator
from GuidanceSystem import GuidanceSystem
from Pre_calc import PreCalculate

# Константы
Rz = 6_371.1e3  # Радиус Земли, м
g0 = 9.81  # Ускорение свободного падения на земле, м/с2
rho0 = 1.2754  # Плотность воздуха на земле, кг/м3

deg = np.pi / 180


@dataclass
class RocketParameters:
    """Параметры ракеты"""
    initial_mass: list[float]  # Стартовая масса каждой ступени, кг
    # Удельный импульс тяги в пустоте каждой ступени, с
    impulse_vacuum: list[float]
    fuel_mass: list[float]  # Масса топлива каждой ступени, кг
    thrust_vacuum: list[float]  # Номинальная тяга в пустоте каждой ступени, кг
    thrust_ground: list[float]  # Номинальная тяга на земле каждой ступени, кг
    mass_cons: list[float]  # Массовый расход каждой ступени, кг
    oper_time: list[float]  # Время работы двигателя каждой ступени, с
    diameter: list[float]  # Диаметр ракеты, м


@dataclass
class TrajectoryParameters:
    """Параметры траектории"""
    initial_altitude: float  # Начальная высота, м
    initial_velocity: float  # Начальная скорость, м/с
    initial_pitch_angle: float  # Начальный угол тангажа, рад
    target_range: float  # Целевая дальность, м
    coast_altitude: float = 300e3  # Приближенная высота активного участка, м
    coast_range: float = 600e3  # Приближенная дальность активного участка, м


RocketParam = RocketParameters(
    initial_mass=[75_000, 20_625],
    impulse_vacuum=[325, 345],
    fuel_mass=[49_900, 15_695],
    thrust_vacuum=[144_231*g0, 27_500*g0],
    thrust_ground=[115_385*g0, 0],
    mass_cons=[443.79, 79.71],
    oper_time=[112.44, 196.90],
    diameter=[3.35, 3.35]
)


class rocket():

    def __init__(self,
                 init_cond: dict,
                 atmosphere: AtmosphereModel,
                 aerodynamics: AerodynamicsCalculator,
                 gravity: GravityCalculator,
                 rocket_param: RocketParameters,
                 optimization: bool = False,
                 dt: float = 0.1
                 ) -> None:
        """
        Класс позволяющий определить траекторию полета ракеты

        Args
        ----

        init_cond
            Начальные условия расчета :
                - V0 - Начальная скорость, м/с
                - X0 - Начальная координата x, м
                - Y0 - Начальная координата y, м
                - pitch_angle0 - Начальный угол тангажа, рад

        atmosphere
            Модель атмосферы

        aerodynamics
            Модель расчета аэродинамики

        gravity
            Модель расчета гравитационного поля

        rocket_param
            Исходные параметры ракеты. Дата класс, содержащий основные параметры.
            Каждый параметр задается в виде списка с параметрами каждой ступени. Количество ступеней не ограничено.

                + **initial_mass**      list[float] Стартовая масса каждой ступени, кг
                + **impulse_vacuum**    list[float] Удельный импульс тяги в пустоте каждой ступени, с
                + **fuel_mass**         list[float] Масса топлива каждой ступени, кг
                + **thrust_vacuum**     list[float] Номинальная тяга в пустоте каждой ступени, кг
                + **thrust_ground**     list[float] Номинальная тяга на земле каждой ступени, кг
                + **mass_cons**         list[float] Массовый расход каждой ступени, кг
                + **oper_time**         list[float] Время работы двигателя каждой ступени, с
                + **diameter**          list[float] Диаметр ступени, м

        optimization
            Оптимизатор траектории

        dt
            Временной шаг интегрирования, с
        """
        self.atmosphere = atmosphere
        self.aerodynamics = aerodynamics
        self.gravity = gravity
        self.optimization = optimization
        self.init_param = rocket_param
        self.dt = dt

        self.rocket_param = self.init_param
        self.num_stages = len(self.rocket_param.initial_mass)

        self.p0 = self.atmosphere.get_properties(0)['pressure']

        self.L = 8_000e3  # Ожидаемая дальность, м

        self.h_к = 300e3  # Приближенная высота активного участка, м
        self.l_к = 600e3  # Приближенная дальность активного участка, м

        self.th = 4

        self.y0 = np.array([
            init_cond["V0"],
            init_cond["X0"],
            init_cond["Y0"],
            init_cond["pitch_angle0"]
        ])

        self.var_theta_н1 = init_cond["pitch_angle0"]  # Начальный угол тангажа

        # Выполнение предварительных вычислений
        self.pre_calc()

        self.guidanceSystem = GuidanceSystem(
            time=self.calc_time_arr(),
            initial_pitch=90*deg,
            final_pitch=self.final_pith_stage,
            vertical_time=self.th
        )

    def calc_time_arr(self):
        time_arr = []
        for time in self.rocket_param.oper_time:
            t = np.arange(0, time + self.dt, self.dt)
            time_arr.append(t)

        return time_arr

    def calc_final_pith_stage(self):
        """Расчет угла тангажа в конце АУТ ступеней"""
        final_pith = []
        final_pith_stage = (10 / (len(self.rocket_param.initial_mass) - 1))
        for i in range(len(self.rocket_param.initial_mass) - 1):

            final_pith.append(self.theta_м_опт +
                              final_pith_stage * deg * (len(self.rocket_param.initial_mass) - i - 1))

        final_pith.append(self.theta_м_опт)

        return final_pith

    def pre_calc(self):

        # Оптимальный угол наклона касательной к траектории относительного местного горизонта, рад
        self.beta_с = (self.L - self.l_к) / Rz
        self.r_к = Rz + self.h_к
        self.theta_м_опт = 0.5 * \
            np.arctan((Rz * np.sin(self.beta_с)) /
                      (self.r_к - Rz * np.cos(self.beta_с)))

        self.final_pith_stage = self.calc_final_pith_stage()

    def _get_current_mass(self, stage, time) -> float:
        return self.rocket_param.initial_mass[stage] - self.rocket_param.mass_cons[stage] * time

    def _get_current_guidance_properties(self, stage, time):
        return self.guidanceSystem.get_properties_stage(stage, time)

    def _get_current_thrust_vacuum(self, stage, time):
        return self.rocket_param.thrust_vacuum[stage]

    def _get_current_thrust_ground(self, stage, time):
        return self.rocket_param.thrust_ground[stage]

    def calc_thrust(self, stage, arr_time, h):
        P = np.zeros_like(arr_time)
        for i, time in enumerate(arr_time):

            atm = self.atmosphere.get_properties(h[i])

            P_vac = self._get_current_thrust_vacuum(stage, time)
            P_ground = self._get_current_thrust_ground(stage, time)
            Sa_p0 = P_vac - P_ground
            P[i] = P_vac - Sa_p0 * atm['pressure']/self.p0

        return P

    def derivatives(self, time, vec):
        V = vec[0]
        y = vec[1]
        x = vec[2]
        theta = vec[3]

        stage = self.current_stage

        # Текущая масса ракеты
        m = self._get_current_mass(stage, time)

        # Угол тангажа
        var_theta = self._get_current_guidance_properties(stage, time)[
            'pitch_angle']

        # Центральный угол
        beta = np.arctan(x/(Rz + y))

        # Угол наклона вектора скорости к местному горизонту
        theta_м = beta + theta

        # Угол атаки
        alpha = var_theta - theta

        # Высота ракеты над поверхностью земли
        h = np.sqrt(x**2 + (Rz + y)**2) - Rz

        # Давление, плотность и скорость звука на высоте
        atm = self.atmosphere.get_properties(h)

        Sa_p0 = self._get_current_thrust_vacuum(
            stage, time) - self._get_current_thrust_ground(stage, time)

        # Площадь миделя ракеты
        S_м = np.pi * self.rocket_param.diameter[stage]**2 / 4

        P = self._get_current_thrust_vacuum(
            stage, time) - Sa_p0 * atm['pressure']/self.p0

        # ускорение свободного падения
        g = g0 * (Rz / (Rz + h))**2

        forces = self.aerodynamics.calculate_forces(
            velocity=V,
            altitude=h,
            mid_area=S_м,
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
        """
        Интегратор
        """
        for i in range(self.num_stages):
            # Определение текущей ступени
            self.current_stage = i

            # Время работы ступени
            oper_time_arr = np.arange(
                0, self.rocket_param.oper_time[i] + self.dt, self.dt, dtype=float)

            if i == 0:
                init_cond = y0
                t, y = self.rk4_system(
                    self.derivatives, init_cond, oper_time_arr, self.dt)
                V = y[:, 0]
                Y = y[:, 1]
                X = y[:, 2]
                theta = y[:, 3]

                h = np.sqrt(X**2 + (Rz + Y)**2) - Rz

                P = self.calc_thrust(self.current_stage, t, h)

            else:
                init_cond = np.array([V[-1], Y[-1], X[-1], theta[-1]])

                t_stage, y = self.rk4_system(
                    self.derivatives, init_cond, oper_time_arr, self.dt)

                V_stage = y[:, 0]
                Y_stage = y[:, 1]
                X_stage = y[:, 2]
                theta_stage = y[:, 3]

                h_stage = np.sqrt(X_stage**2 + (Rz + Y_stage)**2) - Rz

                P_stage = self.calc_thrust(
                    self.current_stage, t_stage, h_stage)

                t = np.concatenate((t, t[-1] + t_stage))
                V = np.concatenate((V, V_stage))
                Y = np.concatenate((Y, Y_stage))
                X = np.concatenate((X, X_stage))
                theta = np.concatenate((theta, theta_stage))

                h = np.concatenate((h, h_stage))
                P = np.concatenate((P, P_stage))

        return t, V, Y, X, theta, h, P

    def get_result(self):

        y0 = self.y0
        t, V, Y, X, theta, h, P = self.solve(y0)

        var_theta = self.guidanceSystem.pitch_angle

        htot = h/1000_000 + Rz/1000_000
        # Давление, плотность и скорость звука на высоте
        p = np.zeros_like(t, dtype=np.float32)
        rho = np.zeros_like(t, dtype=np.float32)
        a = np.zeros_like(t, dtype=np.float32)

        for i in range(len(t)):
            atm = self.atmosphere.get_properties(h[i])
            p[i] = atm['pressure']
            rho[i] = atm['density']
            a[i] = atm['speed_of_sound']

        # Центральный угол
        beta = np.arctan(X/(Rz + Y))

        # Угол атаки
        alpha = var_theta - theta

        # Дальность полета ракеты
        l_к = Rz * beta[-1]

        # Число Маха
        M = V/a

        return [t, V, Y, X, theta, h, htot, p, rho, a, beta, alpha, l_к, P, M, var_theta, self.theta_м_опт]

    def print_plots(self, results):
        t, V, Y, X, theta, h, htot, p, rho, a, beta, alpha, l_к, P, M, var_theta, theta_м_опт = results

        Rz_plot = np.zeros_like(t) + Rz/1000_000
        beta_plot = np.linspace(0, 2*np.pi, t.shape[0])

        fig = plt.figure(figsize=(10, 8))
        ax1 = fig.add_subplot(3, 2, 1)
        ax1.grid(True, linestyle=":")
        ax1.plot(t, h/1000)
        ax1.set(xlabel="t, с", ylabel="Высота h, км")

        ax2 = fig.add_subplot(3, 2, 2, projection='polar')
        ax2.plot(beta_plot, Rz_plot)
        ax2.plot(beta, htot)
        ax2.set(xlabel="Центральный угол")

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
        ax5.plot(t, theta/deg, label="Угол траектории")
        ax5.set(xlabel="t, с", ylabel="Углы, град")
        ax5.legend()

        ax6 = fig.add_subplot(3, 2, 6)
        ax6.grid(True, linestyle=":")
        ax6.plot(X/1000, Y/1000)
        ax6.set(xlabel="Дальность полета X, км", ylabel="Высота полета Y, км")

        plt.tight_layout(pad=3.0)
        plt.show()

    def print_stats(self, results):
        t, V, Y, X, theta, h, htot, p, rho, a, beta, alpha, l_к, P, M, var_theta, theta_м_опт = results
        """ print(f"Стартовая масса 1 ступени: {G_01:.0f} кг")
        print(f"Стартовая масса 2 ступени: {G_02:.0f} кг")
        # print(f"Масса топлива 1 ступени: {self.G_т1:.0f} кг")
        # print(f"Масса топлива 2 ступени: {self.G_т2:.0f} кг")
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
        print(f"Время работы двигателей: {t_к1:.2f} с, {t_к2:.2f} с") """
        print(
            f"Оптимальный угол наклона траектории относительно местного горизонта: {theta_м_опт/deg:.2f} град")
        """ print(
            f"Угол наклона траектории относительно местного горизонта в конце 1 ступени: {theta_м1/deg:.2f} град") """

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
        print(
            f"Угол траектории в конце АУТ: {theta[-1]/deg:.2f} град")


Init_cond = {
    "V0": 0,
    "X0": 0,
    "Y0": 0,
    "pitch_angle0": 90*deg
}

R1 = rocket(Init_cond,
            atmosphere=AtmosphereModel("gost4401_81_geometric_height.csv"),
            aerodynamics=AerodynamicsCalculator(),
            gravity=GravityCalculator(),
            rocket_param=RocketParam,
            optimization=False)


results = R1.get_result()

R1.print_plots(results)
R1.print_stats(results)
