import pandas as pd
from scipy.interpolate import interp1d


class AtmosphereModel:
    def __init__(self, data_path: str) -> None:
        self._load_data(data_path)
        self._build_interpolators()

    def _load_data(self, path):
        self.data = pd.read_csv(path)

    def _build_interpolators(self):
        """
        Функция интерполяции значений
        При выходе за диапазон значений они будут экстраполированы
        """

        self.p_interp = interp1d(
            self.data['h_m'],
            self.data["P_Pa"],
            bounds_error=False,
            fill_value=(self.data['P_Pa'].iloc[0],
                        self.data['P_Pa'].iloc[-1])  # type: ignore
        )

        self.rho_interp = interp1d(
            self.data['h_m'],
            self.data['rho_kg_m3'],
            bounds_error=False,
            fill_value=(self.data['rho_kg_m3'].iloc[0],
                        self.data['rho_kg_m3'].iloc[-1])  # type: ignore
        )
        self.a_interp = interp1d(
            self.data['h_m'],
            self.data['a_m_s'],
            bounds_error=False,
            fill_value=(self.data['a_m_s'].iloc[0],
                        self.data['a_m_s'].iloc[-1])  # type: ignore
        )

    def get_properties(self, altitude: float) -> dict:
        """
        Получить параметры атмосферы на высоте

        Args
        ----
        altitude
            Высота, м

        Return
        ------
        Параметры атмосферы:
            - pressure - Давление на заданной высоте, Па
            - density - Плотность воздуха на заданной высоте, кг/м3
            - speed_of_sound - Скорость звука на заданной высоте, м/с

        """
        return {
            'pressure': self.p_interp(altitude),
            'density': self.rho_interp(altitude),
            'speed_of_sound': self.a_interp(altitude)
        }


def test(self, altitude):
    atm = []
    p = np.zeros_like(altitude, dtype=np.float32)
    rho = np.zeros_like(altitude, dtype=np.float32)
    a = np.zeros_like(altitude, dtype=np.float32)

    for i, h in enumerate(altitude):
        atm = self.get_properties(h)

        p[i] = atm["pressure"]
        rho[i] = atm["density"]
        a[i] = atm["speed_of_sound"]

    fig = plt.figure(figsize=(10, 8))
    ax1 = fig.add_subplot(3, 1, 1)
    ax1.plot(altitude, p)
    ax2 = fig.add_subplot(3, 1, 2)
    ax2.plot(altitude, rho)
    ax3 = fig.add_subplot(3, 1, 3)
    ax3.plot(altitude, a)

    plt.show()


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np
    altitude = np.arange(0, 300e3, 100)
    atm = AtmosphereModel("gost4401_81_geometric_height.csv")
    test(atm, altitude)
