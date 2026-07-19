
class GravityCalculator:
    @staticmethod
    def calculate(altitude: float,
                  g0: float = 9.81,
                  earth_radius: float = 6_371.1e3) -> float:
        """Ускорение свободного падения на высоте"""
        return g0 * (earth_radius / (earth_radius + altitude))**2
