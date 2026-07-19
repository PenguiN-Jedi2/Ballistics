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
            fill_value="extrapolate"  # type: ignore
        )

        self.rho_interp = interp1d(
            self.data['h_m'],
            self.data['rho_kg_m3'],
            fill_value='extrapolate'  # type: ignore
        )
        self.a_interp = interp1d(
            self.data['h_m'],
            self.data['a_m_s'],
            fill_value='extrapolate'  # type: ignore
        )

    def get_properties(self, altitude: float):
        """Получить параметры атмосферы на высоте"""
        return {
            'pressure': self.p_interp(altitude),
            'density': self.rho_interp(altitude),
            'speed_of_sound': self.a_interp(altitude)
        }
