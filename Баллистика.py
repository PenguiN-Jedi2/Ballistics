import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import pandas as pd

# Константы
Rz = 6_371.1e3  # Радиус Земли, м
g0 = 9.81  # Ускорение свободного падения на земле, м/с2
rho0 = 1.2754  # Плотность воздуха на земле, кг/м3

deg = np.pi / 180


class rocket():
    def __init__(self) -> None:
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

        self.dt = 1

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
