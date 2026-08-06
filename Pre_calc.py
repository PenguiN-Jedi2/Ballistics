import numpy as np
from dataclasses import dataclass


g0 = 9.81  # Ускорение свободного падения на земле, м/с2


@dataclass
class RocketParameters:
    """Параметры ракеты"""
    initial_mass: list  # Стартовая масса каждой ступени, кг
    impulse_vacuum: list  # Удельный импульс тяги в пустоте каждой ступени, с
    fuel_mass: list  # Масса топлива каждой ступени, кг
    thrust_vacuum: list  # Номинальная тяга в пустоте каждой ступени, кг
    thrust_ground: list  # Номинальная тяга на земле каждой ступени, кг
    mass_cons: list  # Массовый расход каждой ступени, кг
    oper_time: list  # Время работы двигателя каждой ступени, с
    diameter: list  # Диаметр ракеты, м


@dataclass
class Init_Rocket_Parameters:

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


class PreCalculate:
    def __init__(self, init_param) -> None:
        pass

    def get_rocket_param(self):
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
        return RocketParam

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
