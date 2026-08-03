import numpy as np
from dataclasses import dataclass


@dataclass
class RocketParameters:
    """Параметры ракеты"""
    initial_mass: list  # Стартовая масса каждой ступени, кг
    impulse_vacuum: list  # Удельный импульс тяги в пустоте каждой ступени, с
    fuel_mass: list  # Масса топлива каждой ступени, кг
    thrust_vacuum: list  # Номинальная тяга в пустоте каждой ступени, кг
    mass_cons: list  # Массовый расход каждой ступени, кг
    oper_time: list  # Время работы двигателя каждой ступени, с
