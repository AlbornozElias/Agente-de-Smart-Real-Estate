"""
agents/real_estate_agent.py — Agente orquestador de tasación inmobiliaria.
Sincronizado con el dataset buenos_aires_properties_cleaned_ml.csv (96 features).
"""
from app.services.analisis import estadisticas_zona, propiedades_similares
from app.services.valuacion import valuar_propiedad


class AgenteInmobiliario:
    """
    Agente inteligente de valuación inmobiliaria.
    Orquesta los servicios para generar tasaciones contextualizadas
    usando el modelo Ridge con explicabilidad XAI.
    """

    def __init__(self):
        self.nombre = "Agente Inmobiliario Inteligente"
        self.version = "2.0.0"

    def tasar(
        self,
        property_type: str,
        zona: str,
        surface_total: float,
        surface_covered: float,
        rooms: int,
        bedrooms: int,
        bathrooms: int,
        n_similares: int = 3,
    ) -> dict:
        """
        Pipeline del agente:
        1. Contexto -> 2. Valuación Comercial -> 3. Comparables -> 4. Reporte Comercial
        """
        # Paso 1: Obtener contexto de mercado de la zona
        estadisticas_de_zona = estadisticas_zona(zona)
        if not estadisticas_de_zona:
            return {
                "agente": self.nombre,
                "error": "No se encontraron coincidencias para las características o zona de la propiedad ingresada"
            }

        # Paso 2: Ejecutar motor de inferencia
        try:
            tasacion = valuar_propiedad(
                property_type=property_type,
                zona=zona,
                surface_total=surface_total,
                surface_covered=surface_covered,
                rooms=rooms,
                bedrooms=bedrooms,
                bathrooms=bathrooms,
            )
        except Exception:
            return {
                "agente": self.nombre,
                "error": "No se encontraron coincidencias para las características o zona de la propiedad ingresada"
            }

        # Paso 3: Buscar propiedades comparables similares
        comparables = propiedades_similares(
            zona=zona,
            m2=surface_total,
            ambientes=rooms,
            cantidad=n_similares,
        )

        # Paso 4: Generar reporte narrativo para el usuario
        reporte = self._generar_reporte(tasacion, estadisticas_de_zona)

        return {
            "agente": self.nombre,
            "version": self.version,
            "tasacion": tasacion,
            "contexto_zona": estadisticas_de_zona,
            "propiedades_comparables": comparables,
            "reporte": reporte,
        }

    def _generar_reporte(self, tasacion: dict, estadisticas: dict) -> str:
        """
        Construye una narrativa explicando la valuación en formato comercial y sin tecnicismos.
        """
        precio = tasacion["precio_estimado"]
        zona = tasacion["zona"]
        tipo = tasacion["property_type"]
        st = tasacion["surface_total"]
        sc = tasacion["surface_covered"]
        posicion = tasacion["posicion_mercado"]

        reporte = f"Dictamen de Tasación Comercial para la propiedad de {st:.1f} m² ({sc:.1f} m² cubiertos) en {zona}:\n\n"
        reporte += f"El valor de mercado sugerido es de USD {precio:,.0f}.\n"
        reporte += f"Esta propiedad se posiciona comercialmente: {posicion}.\n\n"

        reporte += "Desglose comercial de la valuación:\n"
        for paso in tasacion.get("reglas_aplicadas", []):
            reporte += f"• {paso}\n"

        reporte += f"\nEl precio por m² promedio en la zona de {zona} es de USD {estadisticas['precio_m2_promedio']:,.2f}. "
        reporte += f"El análisis se respalda en un histórico de {estadisticas['cantidad_propiedades']} propiedades en la zona."

        return reporte

    def _zonas_disponibles(self) -> list[str]:
        from app.data.loader import obtener_zonas_disponibles
        return obtener_zonas_disponibles()
