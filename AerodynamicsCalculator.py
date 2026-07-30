
class AerodynamicsCalculator:
    @staticmethod
    def get_drag_coefficients(mach: float) -> float:
        """Коэффициент лобового сопротивления, Cx"""
        if 0 <= mach < 0.8:
            cx = 0.29
        elif 0.9 < mach <= 1.068:
            cx = mach - 0.51
        else:
            cx = 0.081 + 0.5 * mach**(-1)

        return cx

    @staticmethod
    def get_lift_coefficient(mach: float) -> float:
        """Производная коэффициента подъемной силы по углу атаки, Cy_alpha"""
        if 0 <= mach < 0.25:
            cy_alpha = 2.8
        elif 0.25 <= mach < 1.1:
            cy_alpha = 2.9 + 0.447 * (mach - 0.25)
        elif 1.1 <= mach < 1.6:
            cy_alpha = 3.18 - 0.66 * (mach - 1.1)
        elif 1.6 <= mach < 3.55:
            cy_alpha = 2.85 + 0.35 * (mach - 1.6)
        else:
            cy_alpha = 3.55
        return cy_alpha

    def calculate_forces(self, velocity: float,
                         altitude: float,
                         mid_area: float,
                         angle_of_attack: float,
                         atmosphere) -> dict:
        """Расчет аэродинамических сил"""
        atm = atmosphere.get_properties(altitude)
        mach = velocity / atm['speed_of_sound']
        q = 0.5 * atm['density'] * velocity**2

        cx = self.get_drag_coefficients(mach)
        cy_alpha = self.get_lift_coefficient(mach)

        return {
            'drag': cx * q * mid_area,
            'lift': cy_alpha * q * mid_area * angle_of_attack,
            'mach': mach,
            'dynamic_pressure': q
        }


def test(self):

    from AtmosphereModel import AtmosphereModel
    atm = AtmosphereModel("gost4401_81_geometric_height.csv")
    forces = self.calculate_forces(
        velocity=5000,
        altitude=200e3,
        mid_area=8.818,
        angle_of_attack=5.72*180/3.14,
        atmosphere=atm
    )
    print(forces)


if __name__ == "__main__":
    from AtmosphereModel import AtmosphereModel
    atm = AtmosphereModel("gost4401_81_geometric_height.csv")

    asd = AerodynamicsCalculator()
    test(asd)
