
import unittest
import pandas as pd

from src.predict import (
    cargar_modelo,
    predecir_evento,
    EVENTOS
)


class TestPetroPredict(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.modelo = cargar_modelo()

    def test_prediccion_normal(self):

        resultado = predecir_evento(
            18000000,
            14000000,
            self.modelo
        )

        self.assertIn(resultado["clase"], EVENTOS)
        self.assertGreaterEqual(
            resultado["confianza_modelo"], 0
        )
        self.assertLessEqual(
            resultado["confianza_modelo"], 100
        )

    def test_p_pdg_no_disponible(self):

        resultado = predecir_evento(
            None,
            7660637,
            self.modelo
        )

        self.assertTrue(pd.isna(resultado["P-PDG"]))
        self.assertIn(resultado["clase"], EVENTOS)

    def test_p_pdg_cero(self):

        resultado = predecir_evento(
            0,
            14000000,
            self.modelo
        )

        self.assertTrue(pd.isna(resultado["P-PDG"]))

    def test_p_tpt_invalida(self):

        for valor in [0, -100, float("inf"), float("nan")]:

            with self.subTest(valor=valor):

                with self.assertRaises(ValueError):
                    predecir_evento(
                        18000000,
                        valor,
                        self.modelo
                    )

    def test_probabilidades(self):

        resultado = predecir_evento(
            18000000,
            14000000,
            self.modelo
        )

        suma = sum(
            resultado["probabilidades"].values()
        )

        self.assertAlmostEqual(suma, 100, places=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
