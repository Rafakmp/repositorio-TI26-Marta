# Diccionario de datos

Fuente: UCI Default of Credit Card Clients. La muestra analítica conserva los nombres originales. Las unidades monetarias corresponden a dólares taiwaneses (NT$). El objetivo se separa de los predictores.

| Campo(s) | Tipo usado | Descripción |
|---|---|---|
| `ID` | Identificador | Código único de fila. Se conserva para trazabilidad y se excluye de los modelos. |
| `LIMIT_BAL` | Numérica | Límite de crédito otorgado, en NT$. |
| `SEX` | Categórica | Código de sexo registrado por la fuente (1 o 2). Tratado como categoría, no como magnitud. |
| `EDUCATION` | Categórica | Nivel educativo codificado. Se conservan los códigos de categoría poco frecuente/desconocida. |
| `MARRIAGE` | Categórica | Estado civil codificado; se mantienen los códigos escasos. |
| `AGE` | Numérica | Edad en años. |
| `PAY_0`, `PAY_2`–`PAY_6` | Ordinal | Estado de pago o demora durante seis meses; valores positivos representan meses de atraso, −1 pago puntual y −2 ausencia de consumo según la descripción de la fuente. |
| `BILL_AMT1`–`BILL_AMT6` | Numérica | Importe del estado de cuenta mensual, en NT$. El sufijo 1 corresponde al mes más reciente del periodo observado. |
| `PAY_AMT1`–`PAY_AMT6` | Numérica | Importe de pagos realizados en cada uno de los seis meses, en NT$. |
| `default.payment.next.month` | Binaria, objetivo | 1 indica incumplimiento del pago siguiente; 0 indica que no se registró incumplimiento. No se usa como predictor ni para ajustar GMM. |

## Agrupaciones temporales de los sufijos

`1` es septiembre de 2005, `2` agosto, `3` julio, `4` junio, `5` mayo y `6` abril, según la ficha del dataset. `PAY_0` es el estado de pago más reciente; su numeración no sigue el sufijo de las facturas.

## Variables derivadas

- GMM: logaritmo del límite, logaritmo de la media absoluta de facturas, logaritmo de pagos medios, atraso medio, número de meses atrasados, volatilidad de facturas, utilización media aproximada del límite y razón entre pagos y facturas.
- DQN: límite en escala logarítmica, utilización máxima aproximada, atraso máximo, meses con mora, razón pagos/facturas, pago relativo al límite y estado acumulado de la cartera (proporción aprobada y mora entre aprobadas).

Ingresos, deuda total, obligaciones externas y capacidad de pago contractual no están presentes. No interpretar las variables derivadas como sustitutos exactos de esas medidas.
