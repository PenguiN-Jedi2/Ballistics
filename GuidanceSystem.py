
import numpy as np
from scipy.interpolate import interp1d


class GuidanceSystem:
    """
    Расчет угла тангажа

    Args
    ----
    time : list[ndarray]
        Список массивов времен ndarray для каждой ступени
    initial_pitch : float
        Начальный угол тангажа, рад
    final_pitch : list
        Список конечных углов тангажа для каждой ступени, рад
    vertical_time : float
        Время неизменности начального угла тангажа, с
    """

    def __init__(self,
                 time: list[np.ndarray],
                 initial_pitch: float,
                 final_pitch: list[float],
                 vertical_time: float,

                 ):
        self.time = time
        self.initial_pitch = initial_pitch
        self.final_pitch = final_pitch
        self.vertical_time = vertical_time

        self.stage_pitch_angle = {}

        self._build_interpolators()

    @staticmethod
    def calculate_pitch_angle(initial_pitch, final_pitch, vertical_time, t: np.ndarray) -> np.ndarray:
        """Функция определения угла тангажа"""
        t_end = t[-1]

        pitch_angle = np.zeros_like(t)
        for i in range(len(t)):
            if 0 <= t[i] < vertical_time:
                pitch_angle[i] = initial_pitch

            else:

                pitch_angle[i] = (initial_pitch - final_pitch) / \
                    (t_end - vertical_time)**2 * \
                    (t_end - t[i])**2 + final_pitch

        return pitch_angle

    def _build_interpolators(self):
        """
        Функция расчета угла тангажа и интерполяции значений
        При выходе за диапазон значений они будут экстраполированы
        """
        self.stage_pitch_angle_interp = {}

        for i, t in enumerate(self.time):
            if i == 0:
                self.stage_pitch_angle[f"stage_{i}"] = self.calculate_pitch_angle(
                    self.initial_pitch, self.final_pitch[i], self.vertical_time, t)

                self.stage_pitch_angle_interp[f"stage_{i}"] = interp1d(
                    t,
                    self.stage_pitch_angle[f"stage_{i}"],
                    fill_value="extrapolate"  # type: ignore
                )
                self.flight_time = t
            else:
                init_pitch = self.stage_pitch_angle[f"stage_{i-1}"][-1]

                self.stage_pitch_angle[f"stage_{i}"] = self.calculate_pitch_angle(
                    init_pitch, self.final_pitch[i], 0, t)

                self.stage_pitch_angle_interp[f"stage_{i}"] = interp1d(
                    t,
                    self.stage_pitch_angle[f"stage_{i}"],
                    fill_value="extrapolate"  # type: ignore
                )

                # Суммарное время полета
                self.flight_time = np.concatenate(
                    (self.flight_time, t+self.flight_time[-1]))

        # Угол тангажа на протяжении всего полета
        self.pitch_angle = np.concatenate(
            list(self.stage_pitch_angle.values()))

        # Интерполяция данных
        self.pitch_angle_interp = interp1d(
            self.flight_time,
            self.pitch_angle,
            fill_value="extrapolate"  # type: ignore
        )

    def get_properties_stage(self, stage, time: float):
        """Получить параметры траектории во времени"""
        return {
            'pitch_angle': self.stage_pitch_angle_interp[f"stage_{stage}"](time)
        }

    def get_properties(self, time: float):
        """Получить параметры траектории во времени"""
        return {
            'pitch_angle': self.pitch_angle_interp(time)
        }

    def optimization(self, pitch_angle, trajectory_angle):
        pass


def test():
    if __name__ == "__main__":
        import matplotlib.pyplot as plt

        deg = np.pi / 180

        dt = 1
        t1 = np.arange(0, 112.44 + dt, dt, dtype=float)
        t2 = np.arange(0, 196.90 + dt, dt, dtype=float)
        t3 = np.arange(0, 100 + dt, dt, dtype=float)

        gs = GuidanceSystem([t1, t2, t3], 90*deg, [0.6520386743765577,
                            0.5647722117768412, 0.4775057491771248], 4)

        pitch_angle = gs.pitch_angle
        pitch_angle_int = gs.get_properties(10)["pitch_angle"]/deg
        t = gs.flight_time
        print(pitch_angle_int)

        plt.plot(t, pitch_angle)
        plt.show()


test()
